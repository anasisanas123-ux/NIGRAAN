import os
import re
import sys
import threading
import time
import base64
import binascii
from datetime import datetime, timezone

import cv2
import numpy as np
from flask import Flask, Response, request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from python_engine.behavior_monitor import behavior_monitor
from python_engine.violence_classifier import create_default_classifier
from python_engine.weapon_detector import create_default_weapon_detector
from python_engine.custom_detectors import create_default_custom_detectors
from python_engine.violence_versions import ViolenceVersions
from python_engine.zone_store import ZoneStore
from python_engine.frame_buffer import RollingRate
from python_engine.presence_log import PresenceLog
from python_engine.visitor_watchlist import create_default_watchlist
from python_engine.recorder import create_default_recorder
from python_engine.exam_monitor import create_default_exam_monitor
from python_engine.restricted_monitor import RestrictedAreaMonitor
from python_engine.module_settings import ModuleSettings
from python_engine.alert_feedback import AlertFeedback
from python_engine.normal_footage import NormalFootage


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
feeds = {}
raw_feeds = {}
feed_versions = {}
camera_state = {}
zone_entry_times = {}
zone_last_seen = {}
zone_dwell_samples = {}
lock = threading.Lock()
feed_condition = threading.Condition(lock)
encoded_frames = {}
encoding_locks = {}
preview_rates = {}
violence_classifier = create_default_classifier(config)
weapon_detector = create_default_weapon_detector(config)
custom_detectors = create_default_custom_detectors(config)
violence_versions = ViolenceVersions(
    os.path.join(config.DATA_DIR, "custom_models", "violence"), custom_detectors.incoming, violence_classifier,
    violence_classifier.checkpoint_path, violence_classifier.threshold,
)
if violence_versions.data["active_version"]:
    violence_versions.apply()  # a fine-tuned version was chosen in the Training tab
identity_recognizer = None
zone_store = ZoneStore(config)
# Add-ons. They read frames/results only and never change recognition.
presence_log = PresenceLog(getattr(config, "SIGHTING_INTERVAL_SECONDS", 30))
visitor_watchlist = create_default_watchlist(config)
recorder = create_default_recorder(config)
exam_monitor = create_default_exam_monitor(config)
# Restricted areas use their own person detector, not recognition results.
restricted_monitor = RestrictedAreaMonitor(config, zone_store)

# On/off switches for the optional features (dashboard "Modules" panel).
module_settings = ModuleSettings(
    os.path.join(config.DATA_DIR, "module_settings.json"),
    defaults={
        "weapon": getattr(config, "WEAPON_MODEL_ENABLED", True),
        "violence": getattr(config, "VIOLENCE_MODEL_ENABLED", True),
        "rapid_movement": getattr(config, "BEHAVIOR_MONITOR_ENABLED", True),
    },
)
# Frame-analysing add-ons, by switch. The preview skips any whose enabled is False.
_SWITCHED_MODELS = {
    "weapon": weapon_detector,
    "violence": violence_classifier,
    "restricted": restricted_monitor,
    "exam": exam_monitor,
    "recording": recorder,
    "custom_detectors": custom_detectors,
}


def module_enabled(key):
    return module_settings.enabled(key)


def _apply_module(key, enabled):
    model = _SWITCHED_MODELS.get(key)
    if model is not None:
        model.enabled = bool(enabled)
    if enabled:
        if key == "weapon":
            weapon_detector.preload()
        elif key == "violence":
            violence_classifier.preload()
        return
    # Switching off: finish what is running so nothing is left half-done.
    if key == "recording":
        recorder.stop_all()  # closes the files so they stay playable
    elif key == "exam":
        for camera in list(exam_monitor.active()):
            exam_monitor.stop(camera)  # saves the report; recognition resumes
    print(f"[MODULES] {key} switched off")


for _key in _SWITCHED_MODELS:
    _SWITCHED_MODELS[_key].enabled = module_settings.enabled(_key)
module_settings.on_change(_apply_module)


CUSTOM_PREFIX = "custom:"

# Alert pictures, "wrong alert" marks, ignored spots and sensitivities.
alert_feedback = AlertFeedback(os.path.join(config.DATA_DIR, "alert_feedback"))
_SENSITIVE = {"weapon": weapon_detector, "violence": violence_classifier, "rapid_movement": behavior_monitor}


def _apply_sensitivity(key):
    level = alert_feedback.sensitivity(key)
    if key.startswith(CUSTOM_PREFIX):
        custom_detectors.set_sensitivity(key[len(CUSTOM_PREFIX):], level)
    else:
        _SENSITIVE[key].set_sensitivity(level)


def _connect_alert_feedback():
    weapon_detector.on_alert = lambda alert, frame, label, box: alert_feedback.save(
        alert, "weapon", frame, label=label, box=box)
    weapon_detector.ignore = lambda camera, label, box: alert_feedback.ignored(camera, "weapon", label, box)
    custom_detectors.on_alert = lambda model_id, alert, frame, label, box: alert_feedback.save(
        alert, CUSTOM_PREFIX + model_id, frame, label=label, box=box)
    custom_detectors.ignore = lambda camera, model_id, label, box: alert_feedback.ignored(
        camera, CUSTOM_PREFIX + model_id, label, box)
    violence_classifier.on_alert = lambda alert, clip: alert_feedback.save(alert, "violence", clip[-1], clip=clip)
    for key in list(_SENSITIVE) + [CUSTOM_PREFIX + m["id"] for m in custom_detectors.list_models()]:
        _apply_sensitivity(key)


_connect_alert_feedback()


def _latest_frame(cam_id):
    """The newest camera picture, or None when the camera is offline."""
    with lock:
        frame = raw_feeds.get(cam_id)
        fresh = time.time() - camera_state.get(cam_id, {}).get("updated_epoch", 0) <= 5
    return frame if fresh else None


normal_footage = NormalFootage(os.path.join(config.DATA_DIR, "normal_footage"), _latest_frame)


def _modules_list():
    """Feature switches, then one switch per trained detector (added automatically)."""
    items = module_settings.describe()
    for model in custom_detectors.list_models():
        alerts = ", ".join(model.get("alert_classes") or []) or "no alert classes"
        items.append({
            "key": CUSTOM_PREFIX + model["id"], "label": model.get("name") or model["id"],
            "description": f"Trained detector. Alerts on: {alerts}.",
            "enabled": bool(model.get("enabled")), "parent": "custom_detectors",
        })
    for item in items:
        if item["key"] in _SENSITIVE or item["key"].startswith(CUSTOM_PREFIX):
            item["sensitivity"] = alert_feedback.sensitivity(item["key"])
    return items


@app.route("/sensitivity", methods=["PUT"])
def sensitivity():
    """{"weapon": "low", "custom:<id>": "high", ...}; returns the modules list."""
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to change the sensitivity."}, 403
    changes = request.get_json(silent=True)
    known = set(_SENSITIVE) | {CUSTOM_PREFIX + m["id"] for m in custom_detectors.list_models()}
    try:
        if not isinstance(changes, dict) or not changes:
            raise ValueError("Send the detectors to change, for example {\"weapon\": \"low\"}.")
        for key, level in changes.items():
            if key not in known:
                raise ValueError(f"Unknown detector: {key}")
            if level not in ("low", "normal", "high"):
                raise ValueError("Sensitivity must be low, normal or high.")
        for key, level in changes.items():
            alert_feedback.set_sensitivity(key, level)
            _apply_sensitivity(key)
        return {"success": True, "data": _modules_list()}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    except OSError:
        return {"success": False, "error": "Could not save the sensitivity."}, 500


@app.route("/alert-feedback", methods=["GET", "DELETE"])
def alert_feedback_summary():
    if request.method == "DELETE":
        if not _is_local_request():
            return {"success": False, "error": "Use the local dashboard to delete alert pictures."}, 403
        alert_feedback.clear()
    return {"success": True, "data": alert_feedback.summary()}


@app.route("/alert-feedback/<alert_id>", methods=["POST"])
def mark_alert(alert_id):
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to mark alerts."}, 403
    body = request.get_json(silent=True) or {}
    try:
        return {"success": True, "data": alert_feedback.mark(
            alert_id, body.get("wrong", True), body.get("ignore_spot", False))}
    except KeyError:
        return {"success": False, "error": "This alert is no longer stored."}, 404
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    except OSError:
        return {"success": False, "error": "Could not save your answer."}, 500


@app.route("/alert-feedback/<alert_id>/picture")
def alert_picture(alert_id):
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to see alert pictures."}, 403
    path = alert_feedback.picture(alert_id)
    if not path:
        return {"success": False, "error": "No picture was kept for this alert."}, 404
    with open(path, "rb") as handle:
        return Response(handle.read(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/ignored-spots/<spot_id>", methods=["DELETE"])
def ignored_spot(spot_id):
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to change ignored spots."}, 403
    try:
        alert_feedback.remove_spot(spot_id)
        return {"success": True, "data": alert_feedback.summary()}
    except KeyError:
        return {"success": False, "error": "This spot is already removed."}, 404
    except OSError:
        return {"success": False, "error": "Could not save the ignored spots."}, 500


@app.route("/normal-footage", methods=["GET", "DELETE"])
@app.route("/normal-footage/<cam_id>/<action>", methods=["POST"])
def normal_footage_control(cam_id=None, action=None):
    if request.method != "GET" and not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to record footage."}, 403
    try:
        if request.method == "DELETE":
            normal_footage.clear()
        elif request.method == "POST":
            if cam_id not in config.CAMERA_SOURCES:
                return {"success": False, "error": "Unknown camera."}, 404
            if action == "start":
                normal_footage.start(cam_id, (request.get_json(silent=True) or {}).get("minutes", 10))
            elif action == "stop":
                normal_footage.stop(cam_id)
            else:
                return {"success": False, "error": "Unknown action."}, 404
        return {"success": True, "data": normal_footage.status()}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    except OSError:
        return {"success": False, "error": "Could not save the footage."}, 500


@app.route("/modules", methods=["GET", "PUT"])
def modules():
    if request.method == "PUT":
        if not _is_local_request():
            return {"success": False, "error": "Use the local dashboard to change modules."}, 403
        changes = request.get_json(silent=True)
        try:
            if not isinstance(changes, dict) or not changes:
                raise ValueError("Send the modules to change, for example {\"weapon\": false}.")
            detectors = {k[len(CUSTOM_PREFIX):]: v for k, v in changes.items() if k.startswith(CUSTOM_PREFIX)}
            features = {k: v for k, v in changes.items() if not k.startswith(CUSTOM_PREFIX)}
            known = {m["id"] for m in custom_detectors.list_models()}
            for model_id, value in detectors.items():
                if model_id not in known:
                    raise ValueError(f"Unknown module: {CUSTOM_PREFIX}{model_id}")
                if not isinstance(value, bool):
                    raise ValueError(f"{CUSTOM_PREFIX}{model_id} must be true or false.")
            if features:
                module_settings.update(features)
            for model_id, value in detectors.items():
                custom_detectors.update_model(model_id, {"enabled": value})
            return {"success": True, "data": _modules_list()}
        except ValueError as error:
            return {"success": False, "error": str(error)}, 400
        except OSError:
            return {"success": False, "error": "Could not save the module settings."}, 500
    return {"success": True, "data": _modules_list()}


@app.route("/custom-models", methods=["GET", "POST"])
def custom_models():
    """Detectors trained in the dashboard. POST deploys weights from data/custom_models/_incoming."""
    if request.method == "GET":
        return {"success": True, "data": custom_detectors.list_models()}
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to deploy detectors."}, 403
    body = request.get_json(silent=True) or {}
    try:
        model = custom_detectors.deploy(
            name=body.get("name", ""), weights_file=str(body.get("weights_file", "")),
            classes=body.get("classes"), metrics=body.get("metrics"), job_id=body.get("job_id"),
            dataset=body.get("dataset"), imgsz=int(body.get("imgsz") or 640), model_id=body.get("model_id"),
            threshold=body.get("threshold"),
        )
    except KeyError:
        return {"success": False, "error": "Detector not found."}, 404
    except (ValueError, TypeError) as error:
        return {"success": False, "error": str(error)}, 400
    except OSError:
        return {"success": False, "error": "Could not save the detector."}, 500
    return {"success": True, "data": model}, 201


@app.route("/violence-model", methods=["GET", "POST", "PUT"])
def violence_model_versions():
    """Original + fine-tuned violence models. POST deploys, PUT {active_version} switches or rolls back."""
    if request.method == "GET":
        return {"success": True, "data": violence_versions.describe()}
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to change the violence model."}, 403
    body = request.get_json(silent=True) or {}
    try:
        if request.method == "POST":
            data = violence_versions.deploy(str(body.get("weights_file", "")), body.get("threshold", 0.5),
                                            body.get("metrics"), body.get("job_id"), body.get("dataset"))
            return {"success": True, "data": data}, 201
        if body.get("delete_version") is not None:
            return {"success": True, "data": violence_versions.delete(body["delete_version"])}
        return {"success": True, "data": violence_versions.activate(body.get("active_version"))}
    except KeyError:
        return {"success": False, "error": "Version not found."}, 404
    except (ValueError, TypeError) as error:
        return {"success": False, "error": str(error)}, 400
    except OSError:
        return {"success": False, "error": "Could not save the violence model."}, 500


@app.route("/custom-models/<model_id>", methods=["PUT", "DELETE"])
def custom_model(model_id):
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to change detectors."}, 403
    try:
        if request.method == "DELETE":
            custom_detectors.delete_model(model_id)
            alert_feedback.forget_detector(CUSTOM_PREFIX + model_id)
            return {"success": True}
        return {"success": True, "data": custom_detectors.update_model(model_id, request.get_json(silent=True))}
    except KeyError:
        return {"success": False, "error": "Detector not found."}, 404
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    except OSError:
        return {"success": False, "error": "Could not save the detector settings."}, 500


@app.route("/zones/<cam_id>", methods=["GET", "PUT"])
def camera_zones(cam_id):
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard for camera settings."}, 403
    try:
        if request.method == "PUT":
            value = zone_store.save(cam_id, request.get_json(silent=True))
            with lock:
                for mapping in (zone_entry_times, zone_last_seen, zone_dwell_samples):
                    for key in list(mapping):
                        if key[0] == cam_id:
                            mapping.pop(key, None)
            behavior_monitor.reset_camera(cam_id)
        else:
            value = zone_store.get(cam_id)
        return {"success": True, "data": value}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    except OSError:
        return {"success": False, "error": "Could not save camera zones."}, 500


def set_identity_recognizer(recognizer):
    global identity_recognizer
    identity_recognizer = recognizer


unknown_stores = None


def set_unknown_stores(reid, faces, presence):
    global unknown_stores
    unknown_stores = (reid, faces, presence)


def _is_local_request():
    return request.remote_addr in ("127.0.0.1", "::1")


@app.route("/enroll", methods=["POST"])
def enroll_identity():
    if not _is_local_request():
        return {
            "success": False,
            "error": "Enrollment is available through the local dashboard only.",
        }, 403
    if identity_recognizer is None:
        return {"success": False, "error": "Recognition engine is not ready."}, 503
    body = request.get_json(silent=True) or {}
    data_urls = body.get("images")
    if not isinstance(data_urls, list) or not data_urls or len(data_urls) > 12:
        return {"success": False, "error": "Provide between 1 and 12 enrollment images."}, 400
    images = []
    for data_url in data_urls:
        if not isinstance(data_url, str) or "," not in data_url:
            return {"success": False, "error": "An enrollment image is invalid."}, 400
        header, encoded = data_url.split(",", 1)
        if header not in (
            "data:image/jpeg;base64",
            "data:image/png;base64",
            "data:image/webp;base64",
        ):
            return {"success": False, "error": "Use JPEG, PNG, or WebP enrollment photos."}, 400
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            return {"success": False, "error": "An enrollment image is not valid base64."}, 400
        if not raw or len(raw) > 1024 * 1024:
            return {"success": False, "error": "Each enrollment photo must be under 1 MB."}, 400
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return {"success": False, "error": "An enrollment photo could not be decoded."}, 400
        images.append(image)
    try:
        result = identity_recognizer.add_identity_from_images(
            body.get("identity_id"),
            body.get("name"),
            images,
            role=body.get("role", "student"),
            valid_until=body.get("valid_until"),
        )
        return {"success": True, "data": result}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    except Exception as error:
        app.logger.exception("Identity enrollment failed")
        return {"success": False, "error": f"Could not enroll identity: {error}"}, 500


@app.route("/enroll-folder", methods=["POST"])
def enroll_identity_folder():
    """Enroll from every photo saved in the person's folder (new and earlier)."""
    if not _is_local_request():
        return {
            "success": False,
            "error": "Enrollment is available through the local dashboard only.",
        }, 403
    if identity_recognizer is None:
        return {"success": False, "error": "Recognition engine is not ready."}, 503
    body = request.get_json(silent=True) or {}
    try:
        result = identity_recognizer.enroll_from_folder(
            body.get("identity_id"),
            body.get("name"),
            body.get("folder"),
            role=body.get("role", "student"),
            valid_until=body.get("valid_until"),
        )
        return {"success": True, "data": result}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    except Exception as error:
        app.logger.exception("Folder enrollment failed")
        return {"success": False, "error": f"Could not enroll identity: {error}"}, 500


@app.route("/identity/<identity_id>", methods=["DELETE"])
def remove_identity(identity_id):
    if not _is_local_request():
        return {
            "success": False,
            "error": "Identity management is available through the local dashboard only.",
        }, 403
    if identity_recognizer is None:
        return {"success": False, "error": "Recognition engine is not ready."}, 503
    try:
        _watch_visitor_before_removal(identity_id, request.args.get("reason", "checked out"))
    except Exception:
        app.logger.exception("Could not add visitor to the watch list")
    try:
        return {"success": True, "data": identity_recognizer.remove_identity(identity_id)}
    except Exception as error:
        app.logger.exception("Identity removal failed")
        return {"success": False, "error": f"Could not remove identity: {error}"}, 500


def _watch_visitor_before_removal(identity_id, reason):
    """Keep a removed visitor's face so the watch list can spot them later.

    Expired visitors are not loaded into the live gallery after a restart, so
    fall back to the embedding file and roles.json that are still on disk.
    """
    import json

    identity_id = str(identity_id)
    role = identity_recognizer.known_roles.get(identity_id)
    name = identity_recognizer.known_names.get(identity_id)
    embeddings = identity_recognizer.known_embeddings.get(identity_id)
    if role is None or embeddings is None:
        try:
            with open(os.path.join(config.EMBEDDINGS_DIR, "roles.json"), "r", encoding="utf-8") as handle:
                role = (json.load(handle).get(identity_id) or {}).get("role", role)
        except (OSError, ValueError):
            pass
        path = os.path.join(config.EMBEDDINGS_DIR, f"{identity_id}.npy")
        if embeddings is None and os.path.isfile(path):
            embeddings = np.load(path, allow_pickle=False)
    if role != "visitor" or embeddings is None:
        return
    reason = "expired" if str(reason).lower() == "expired" else "checked out"
    visitor_watchlist.add(identity_id, name or identity_id, np.asarray(embeddings), reason=reason)


@app.route("/unknowns", methods=["DELETE"])
@app.route("/unknowns/<global_id>", methods=["DELETE"])
def delete_unknowns(global_id=None):
    """Forget one unknown person, or all of them: body and face samples and pictures."""
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to delete unknown people."}, 403
    if unknown_stores is None:
        return {"success": False, "error": "Recognition engine is not ready."}, 503
    if global_id is not None and not re.fullmatch(r"UNK-\d{1,6}", global_id):
        return {"success": False, "error": "Unknown ID is not valid."}, 400
    reid, faces, presence = unknown_stores
    try:
        if global_id is None:
            removed = sorted(set(reid.clear()) | set(faces.identities()))
        else:
            global_id = reid.resolve(global_id)
            removed = [global_id] if reid.remove(global_id) or faces.get_sample_count(global_id) else []
        for identity in removed:
            faces.remove(identity)
            presence.forget_identity(identity)
        return {"success": True, "data": {"removed": removed}}
    except OSError as error:
        return {"success": False, "error": f"Could not delete the files: {error}"}, 500


@app.route("/restart", methods=["POST"])
def restart_engine():
    if not _is_local_request():
        return {"success": False, "error": "Use the local dashboard to restart the engine."}, 403
    from python_engine.restart import restart

    def finish():
        for camera in list(exam_monitor.active()):
            exam_monitor.stop(camera)  # saves the report
        recorder.stop_all()            # closes files so they stay playable

    restart(before_exit=finish)
    return {"success": True, "data": {"restarting": True}}


@app.route("/sightings")
def sightings():
    try:
        after = int(request.args.get("after", 0))
    except ValueError:
        after = 0
    return {"success": True, "data": presence_log.since(after)}


def _local_only():
    if not _is_local_request():
        return {"success": False, "error": "Available through the local dashboard only."}, 403
    return None


@app.route("/recordings/status")
def recording_status():
    return {"success": True, "data": recorder.status()}


@app.route("/recordings/<cam_id>/<action>", methods=["POST"])
def recording_control(cam_id, action):
    denied = _local_only()
    if denied:
        return denied
    if cam_id not in config.CAMERA_SOURCES:
        return {"success": False, "error": "Unknown camera."}, 404
    try:
        if action == "start":
            if not module_settings.enabled("recording"):
                return {"success": False, "error": "Recording is switched off in Modules."}, 409
            body = request.get_json(silent=True) or {}
            return {"success": True, "data": recorder.start(cam_id, body.get("label", ""))}
        if action == "stop":
            return {"success": True, "data": recorder.stop(cam_id)}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    return {"success": False, "error": "Unknown action."}, 404


@app.route("/restricted/status")
def restricted_status():
    return {"success": True, "data": restricted_monitor.status()}


@app.route("/restricted/log")
def restricted_log():
    date = request.args.get("date") or datetime.now().strftime("%Y-%m-%d")
    try:
        return {"success": True, "data": restricted_monitor.log(date)}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400


@app.route("/exam/status")
def exam_status():
    return {"success": True, "data": exam_monitor.status()}


@app.route("/exam/<cam_id>/<action>", methods=["POST"])
def exam_control(cam_id, action):
    denied = _local_only()
    if denied:
        return denied
    if cam_id not in config.CAMERA_SOURCES:
        return {"success": False, "error": "Unknown camera."}, 404
    try:
        if action == "start":
            if not module_settings.enabled("exam"):
                return {"success": False, "error": "Exam mode is switched off in Modules."}, 409
            body = request.get_json(silent=True) or {}
            return {"success": True, "data": exam_monitor.start(cam_id, body.get("name", ""))}
        if action == "stop":
            result = exam_monitor.stop(cam_id)
            if result is None:
                return {"success": False, "error": "No exam is running on this camera."}, 404
            return {"success": True, "data": result}
        if action == "relearn":
            result = exam_monitor.relearn_seats(cam_id)
            if result is None:
                return {"success": False, "error": "No exam is running on this camera."}, 404
            return {"success": True, "data": result}
    except ValueError as error:
        return {"success": False, "error": str(error)}, 400
    return {"success": False, "error": "Unknown action."}, 404


@app.route("/exam/reports")
def exam_reports():
    return {"success": True, "data": exam_monitor.reports()}


@app.route("/exam/reports/<session_id>", methods=["GET", "DELETE"])
def exam_report(session_id):
    if request.method == "DELETE":
        denied = _local_only()
        if denied:
            return denied
        try:
            if not exam_monitor.delete_report(session_id):
                return {"success": False, "error": "Exam report not found."}, 404
        except ValueError as error:
            return {"success": False, "error": str(error)}, 409
        return {"success": True}
    report = exam_monitor.report(session_id)
    if report is None:
        return {"success": False, "error": "Exam report not found."}, 404
    return {"success": True, "data": report}


@app.route("/rebuild-embeddings", methods=["POST"])
def rebuild_embeddings():
    if not _is_local_request():
        return {
            "success": False,
            "error": "Embedding rebuild is available through the local dashboard only.",
        }, 403
    if identity_recognizer is None:
        return {"success": False, "error": "Recognition engine is not ready."}, 503
    try:
        result = identity_recognizer.rebuild_from_saved_photos()
        return {"success": True, "data": result}, 200
    except Exception as error:
        app.logger.exception("Embedding rebuild failed")
        return {"success": False, "error": f"Could not rebuild embeddings: {error}"}, 500


def update_analysis(cam_id, detections, source_shape, telemetry=None):
    """Only new, processed frames drive activity/occupancy decisions."""
    now = time.time()
    for key, addon in (
        ("attendance", lambda: presence_log.record(cam_id, detections)),
        ("visitor_watchlist", lambda: visitor_watchlist.check(cam_id, detections)),
    ):
        if not module_settings.enabled(key):
            continue
        try:
            addon()
        except Exception as error:  # an add-on must never stop recognition
            print(f"[ADD-ON ERROR] {cam_id}: {type(error).__name__}: {error}")
    try:
        # The weapon detector zooms in on these people to find small hand-held objects.
        frame_height, frame_width = source_shape[:2]
        people = []
        for detection in detections:
            box = detection.get("body_bbox") or detection.get("bbox")
            if box is not None and len(box) == 4 and frame_width and frame_height:
                x1, y1, x2, y2 = [float(v) for v in box]
                people.append([x1 / frame_width, y1 / frame_height, x2 / frame_width, y2 / frame_height])
        weapon_detector.set_people(cam_id, people)
        violence_classifier.set_people(cam_id, people)  # a fight needs two people; also zooms in on them
    except Exception as error:
        print(f"[ADD-ON ERROR] {cam_id}: weapon person boxes: {type(error).__name__}: {error}")
    if module_settings.enabled("rapid_movement"):
        # Rapid-movement cues only. Restricted zones are handled by
        # restricted_monitor, which does not depend on recognition.
        behavior_monitor.update(cam_id, detections, source_shape, ())
    with lock:
        zone_metrics = []
        roi = getattr(config, "DETECTION_ZONE", {}).get(cam_id)
        if roi and len(roi) == 4:
            frame_height, frame_width = source_shape
            x1n, y1n, x2n, y2n = [float(value) for value in roi]
            inside = set()

            for detection in detections:
                bbox = detection.get("body_bbox") or detection.get("bbox")
                if bbox is None or len(bbox) != 4:
                    continue
                try:
                    x1, y1, x2, y2 = [float(value) for value in bbox]
                except (TypeError, ValueError):
                    continue
                center_x = ((x1 + x2) * 0.5) / max(frame_width, 1)
                center_y = ((y1 + y2) * 0.5) / max(frame_height, 1)
                if x1n <= center_x <= x2n and y1n <= center_y <= y2n:
                    identity = (
                        detection.get("global_person_id")
                        or detection.get("global_id")
                        or detection.get("student_id")
                        or detection.get("person_id")
                        or detection.get("tracker_id")
                    )
                    if identity is not None:
                        inside.add(str(identity))

            zone_key = (cam_id, "primary")
            monotonic_now = time.monotonic()
            grace = float(getattr(config, "ZONE_TRACK_GRACE_SECONDS", 1.0))
            expired = [
                key
                for key in zone_entry_times
                if key[0] == cam_id
                and key[1] not in inside
                and monotonic_now - zone_last_seen.get(key, 0.0) > grace
            ]
            for key in expired:
                last_seen = zone_last_seen.pop(key, monotonic_now)
                ended_at = min(monotonic_now, last_seen + grace)
                duration = max(0.0, ended_at - zone_entry_times.pop(key))
                zone_last_seen.pop(key, None)
                samples = zone_dwell_samples.setdefault(zone_key, [])
                samples.append(duration)
                del samples[:-50]

            for identity in inside:
                key = (cam_id, identity)
                zone_entry_times.setdefault(key, monotonic_now)
                zone_last_seen[key] = monotonic_now
            current_dwell = [
                max(0.0, monotonic_now - zone_entry_times[(cam_id, identity)])
                for identity in inside
            ]
            dwell_samples = zone_dwell_samples.get(zone_key, []) + current_dwell
            zone_metrics.append(
                {
                    "zone_id": "primary",
                    "name": getattr(config, "DETECTION_ZONE_NAMES", {}).get(
                        cam_id, f"{cam_id} zone"
                    ),
                    "occupancy": len(inside),
                    "average_dwell_seconds": (
                        sum(dwell_samples) / len(dwell_samples) if dwell_samples else 0.0
                    ),
                }
            )

        previous = camera_state.get(cam_id, {})
        camera_state[cam_id] = {
            **previous,
            "last_analysis_epoch": now,
            "active_tracks": len(detections),
            "zones": zone_metrics,
            **(telemetry or {}),
        }


def publish_preview(cam_id, frame, raw_frame=None, captured_at=None, telemetry=None):
    """Publish one rendered frame, shared by browser and desktop viewers."""
    now = time.time()
    captured_at = now if captured_at is None else captured_at
    with feed_condition:
        feeds[cam_id] = frame
        if raw_frame is not None:
            # Camera frames are immutable after publication; snapshot copies on use.
            raw_feeds[cam_id] = raw_frame
        feed_versions[cam_id] = feed_versions.get(cam_id, 0) + 1
        previous = camera_state.get(cam_id, {})
        fps = preview_rates.setdefault(cam_id, RollingRate()).tick()
        camera_state[cam_id] = {
            **previous,
            "updated_epoch": captured_at,
            "last_preview_epoch": now,
            "last_frame_at": datetime.fromtimestamp(captured_at, timezone.utc).isoformat(),
            "fps": round(fps, 1),
            **(telemetry or {}),
        }
        feed_condition.notify_all()


def update_feed(cam_id, frame, detections=None, source_shape=None, activity_frame=None):
    """Compatibility for callers that publish analysis and preview together."""
    detections = [] if detections is None else detections
    update_analysis(cam_id, detections, source_shape or frame.shape[:2])
    if activity_frame is not None:
        violence_classifier.update(cam_id, activity_frame)
        weapon_detector.update(cam_id, activity_frame)
        custom_detectors.update(cam_id, activity_frame)
    if weapon_detector.enabled:
        frame = weapon_detector.annotate(cam_id, frame)
    if custom_detectors.enabled:
        frame = custom_detectors.annotate(cam_id, frame)
    if cam_id in config.CAMERA_SOURCES:
        frame = zone_store.annotate(cam_id, frame)
    publish_preview(cam_id, frame, activity_frame)


def encoded_frame(cam_id):
    """Lazy encoding, at most once per version across concurrent viewers."""
    with lock:
        encoding_lock = encoding_locks.setdefault(cam_id, threading.Lock())
    with encoding_lock:
        with lock:
            version, frame = feed_versions.get(cam_id, 0), feeds.get(cam_id)
            cached = encoded_frames.get(cam_id)
            if frame is None:
                return None
            if cached and cached[0] == version:
                return cached
        success, buffer = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, getattr(config, "PREVIEW_JPEG_QUALITY", 70)]
        )
        if not success:
            return None
        result = (version, buffer.tobytes())
        with lock:
            encoded_frames[cam_id] = result
        return result


def generate(cam_id):
    last_version = -1
    while True:
        with feed_condition:
            fresh = feed_condition.wait_for(
                lambda: cam_id in feeds and feed_versions.get(cam_id, 0) > last_version, timeout=1
            )
        if not fresh:
            continue
        result = encoded_frame(cam_id)
        if result is None:
            time.sleep(0.02)
            continue
        last_version, jpeg = result
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


@app.route("/video_feed/<cam_id>")
def video_feed(cam_id):
    if cam_id not in config.CAMERA_SOURCES:
        return {"success": False, "error": "Unknown camera."}, 404
    return Response(
        generate(cam_id),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/health")
def health():
    now = time.time()
    with lock:
        cameras = {}
        for cam_id in config.CAMERA_SOURCES:
            state = camera_state.get(cam_id)
            age = (
                max(0.0, now - state["updated_epoch"])
                if state and "updated_epoch" in state
                else None
            )
            analysis_age = now - state.get("last_analysis_epoch", now) if state else None
            roi = getattr(config, "DETECTION_ZONE", {}).get(cam_id)
            zone_name = getattr(config, "DETECTION_ZONE_NAMES", {}).get(cam_id, f"{cam_id} zone")
            zones = state.get("zones", []) if state else []
            if roi and not zones:
                zones = [
                    {
                        "zone_id": "primary",
                        "name": zone_name,
                        "occupancy": 0,
                        "average_dwell_seconds": 0.0,
                    }
                ]
            cameras[cam_id] = {
                "status": "online" if age is not None and age <= 5.0 else "offline",
                "last_frame_at": state.get("last_frame_at") if state else None,
                "frame_age_seconds": round(age, 1) if age is not None else None,
                "fps": state.get("fps", 0.0) if state else 0.0,
                "active_tracks": (
                    state.get("active_tracks", 0)
                    if state and age is not None and age <= 5 and analysis_age <= 2
                    else 0
                ),
                "capture_fps": state.get("capture_fps", 0) if state else 0,
                "source_width": state.get("source_width") if state else None,
                "source_height": state.get("source_height") if state else None,
                "processed_fps": state.get("processed_fps", 0) if state else 0,
                "inference_ms": state.get("inference_ms") if state else None,
                "person_ms": state.get("person_ms") if state else None,
                "face_ms": state.get("face_ms") if state else None,
                "dropped_inference_frames": (
                    state.get("dropped_inference_frames", 0) if state else 0
                ),
                "inference_age_seconds": (
                    round(now - state["analysis_frame_at"], 3)
                    if state and "analysis_frame_at" in state
                    else None
                ),
                "overlay_age_seconds": state.get("overlay_age_seconds") if state else None,
                "zones": zones,
            }
    return {"status": "ok", "cameras": cameras}


@app.route("/snapshot/<cam_id>")
def snapshot(cam_id):
    """Reuse an open engine camera for enrollment without opening it twice."""
    if cam_id not in config.CAMERA_SOURCES:
        return {"success": False, "error": "Unknown camera."}, 404
    with lock:
        frame = raw_feeds.get(cam_id)
        updated = camera_state.get(cam_id, {}).get("updated_epoch", 0)
        if frame is None or time.time() - updated > 5:
            return {
                "success": False,
                "error": "Camera is offline. Start the Python engine or select another camera.",
            }, 503
        frame = frame.copy()
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return {"success": False, "error": "Could not capture camera frame."}, 503
    return Response(encoded.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


def _switched_status(model):
    """A model's status, reported as 'disabled' while it is switched off in Modules."""
    status = model.status()
    if not getattr(model, "enabled", True):
        status["state"] = "disabled"
    return status


@app.route("/behavior-alerts")
def behavior_alerts():
    """Return recent, non-identifying review cues and model readiness."""
    alerts = (
        behavior_monitor.snapshot() + violence_classifier.snapshot() + weapon_detector.snapshot()
        + custom_detectors.snapshot()
        + visitor_watchlist.snapshot() + exam_monitor.snapshot() + restricted_monitor.snapshot()
    )
    alerts = [{**item, "feedback": alert_feedback.describe(item["id"])} if item.get("id") else item for item in alerts]
    alerts.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
    return {
        "status": "ok",
        "alerts": alerts[:200],
        "violence_model": _switched_status(violence_classifier),
        "weapon_model": _switched_status(weapon_detector),
        "custom_detectors": custom_detectors.status(),
        "exam": {"state": exam_monitor.status()["state"], "error": exam_monitor.status()["error"]},
        "visitor_watchlist": visitor_watchlist.status(),
        "monitor": {
            "enabled": bool(getattr(config, "BEHAVIOR_MONITOR_ENABLED", True)),
            "restricted_zone_cameras": [
                cam_id
                for cam_id, zones in getattr(config, "BEHAVIOR_RESTRICTED_ZONES", {}).items()
                if zones
            ],
        },
    }


def start_engine():
    # Load the review models now, so their status is accurate and the first
    # camera frames are analysed straight away.
    if module_settings.enabled("weapon"):
        weapon_detector.preload()
    if module_settings.enabled("violence"):
        violence_classifier.preload()
    app.run(
        host=config.ENGINE_HOST,
        port=config.ENGINE_PORT,
        threaded=True,
        debug=False,
        use_reloader=False,
    )
