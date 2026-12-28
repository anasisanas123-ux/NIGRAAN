"""Detectors trained by the client in the dashboard's Training tab (hard hats,
safety vests, ID cards, smoke ...), running live on every camera.

Each deployed detector keeps all its versions, so a bad retrain can be rolled
back. The choice of which classes raise an alert (e.g. "no_helmet" but not
"helmet") is made per detector. Like the gun/knife detector, an alert needs
the class in 2 of the last 4 checks of a camera (one check alone never alerts),
and the same alert is not repeated within the cooldown. A Low / Normal / High
sensitivity moves the alert score and the number of checks needed.

Layout under data/custom_models/:
    registry.json
    <model_id>/v1.pt, v2.pt ...
    _incoming/          weights downloaded from the trainer, waiting to deploy
"""
import json
import os
import re
import secrets
import shutil
import threading
import time
from collections import deque

import cv2

from python_engine.alert_feedback import new_alert_id

ALERT_WORDS = ("no", "head", "not", "without", "missing", "gun", "pistol", "rifle", "knife", "weapon",
               "fire", "smoke", "flame", "fight", "violence")
SAFE_ID = re.compile(r"^[a-z0-9-]{1,60}$")


def default_alert_classes(classes):
    """Guess which classes are worth an alert: 'no_helmet', 'without vest', 'gun', 'smoke' ..."""
    picked = []
    for name in classes:
        words = re.split(r"[^a-z0-9]+", str(name).lower())
        if any(word in ALERT_WORDS for word in words) or str(name).lower().startswith(("no", "without")):
            picked.append(name)
    return picked


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class CustomDetectors:
    def __init__(self, folder, interval=1.0, confirm=2, window=4, cooldown=30.0, strong_score=None,
                 result_ttl=2.5, use_gpu=True):
        self.folder = folder
        self.incoming = os.path.join(folder, "_incoming")
        self.registry_path = os.path.join(folder, "registry.json")
        self.interval, self.confirm, self.window = float(interval), int(confirm), int(window)
        self.cooldown, self.result_ttl = float(cooldown), float(result_ttl)
        # Optional: one hit this confident alerts at once. Off, because a detector trained
        # on few pictures can be very sure and still wrong.
        self.strong_score = float("inf") if strong_score is None else float(strong_score)
        self._levels = {}      # model_id -> "low" | "high" (normal when missing)
        self.on_alert = None   # called with (model_id, alert, frame, label, box) after an alert
        self.ignore = None     # (camera, model_id, label, box) -> True for a silenced spot
        self.use_gpu = use_gpu
        self.enabled = True
        self._lock = threading.Condition()
        self._models = self._load_registry()
        self._loaded = {}        # model_id -> (version, YOLO) or (version, None, error)
        self._pending = {}       # camera -> (frame, captured_at)
        self._last_check = {}
        self._results = {}       # (camera, model_id) -> {"captured_at", "detections"}
        self._history = {}       # (camera, model_id, class) -> deque of bools
        self._last_alert = {}
        self._alerts = deque(maxlen=200)
        self._worker = None
        self._device = None

    # ------------------------------------------------------------ registry
    def _load_registry(self):
        try:
            with open(self.registry_path, encoding="utf-8") as handle:
                data = json.load(handle)
            return {m["id"]: m for m in data.get("models", []) if SAFE_ID.match(m.get("id", ""))}
        except (OSError, ValueError, KeyError, AttributeError):
            return {}

    def _save_registry(self):
        os.makedirs(self.folder, exist_ok=True)
        temp = f"{self.registry_path}.tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump({"models": list(self._models.values())}, handle, indent=2)
        os.replace(temp, self.registry_path)

    def _weights(self, model, version=None):
        version = version or model["active_version"]
        return os.path.join(self.folder, model["id"], f"v{int(version)}.pt")

    def list_models(self):
        with self._lock:
            models = [json.loads(json.dumps(m)) for m in self._models.values()]
            for model in models:
                loaded = self._loaded.get(model["id"])
                model["runtime"] = ({"state": "error", "error": loaded[2]} if loaded and len(loaded) > 2
                                    else {"state": "loaded", "device": self._device} if loaded
                                    else {"state": "idle" if model["enabled"] else "off"})
        return sorted(models, key=lambda m: m["created_at"])

    def deploy(self, name, weights_file, classes, metrics=None, job_id=None, dataset=None, imgsz=640,
               model_id=None, threshold=None):
        """Add weights as a new detector, or as a new version of model_id. Returns the model."""
        source = os.path.realpath(weights_file)
        if not source.startswith(os.path.realpath(self.incoming) + os.sep) or not os.path.isfile(source):
            raise ValueError("The trained weights were not found.")
        classes = [str(c) for c in classes or []]
        if not classes:
            raise ValueError("The detector has no classes.")
        try:  # the alert score found best during training; 0.5 when the trainer gave none
            threshold = min(0.95, max(0.05, float(threshold))) if threshold is not None else None
        except (TypeError, ValueError):
            threshold = None
        with self._lock:
            if model_id:
                model = self._models.get(model_id)
                if not model:
                    raise KeyError(model_id)
                if model["classes"] != classes:
                    raise ValueError("A new version must have the same classes as the detector "
                                     f"({', '.join(model['classes'])}). Deploy it as a new detector instead.")
            else:
                slug = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:40] or "detector"
                model_id = f"{slug}-{secrets.token_hex(2)}"
                model = {"id": model_id, "name": str(name).strip()[:80] or "Custom detector", "classes": classes,
                         "alert_classes": default_alert_classes(classes), "threshold": threshold or 0.5, "enabled": True,
                         "versions": [], "active_version": None, "created_at": _now_iso()}
            version = max([v["version"] for v in model["versions"]] or [0]) + 1
            target = os.path.join(self.folder, model_id, f"v{version}.pt")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.move(source, target)
            model["versions"].append({"version": version, "job_id": job_id, "dataset": dataset,
                                      "metrics": metrics or {}, "imgsz": int(imgsz), "created_at": _now_iso(),
                                      "threshold": threshold if threshold is not None else model["threshold"]})
            model["active_version"] = version
            if threshold is not None:
                model["threshold"] = threshold
            self._models[model_id] = model
            self._save_registry()
            self._loaded.pop(model_id, None)
            self._start_worker()
            return json.loads(json.dumps(model))

    def update_model(self, model_id, changes):
        with self._lock:
            model = self._models.get(model_id)
            if not model:
                raise KeyError(model_id)
            changes = changes or {}
            updated = dict(model)
            if "name" in changes:
                updated["name"] = str(changes["name"]).strip()[:80] or model["name"]
            if "enabled" in changes:
                if not isinstance(changes["enabled"], bool):
                    raise ValueError("enabled must be true or false.")
                updated["enabled"] = changes["enabled"]
            if "alert_classes" in changes:
                picked = changes["alert_classes"]
                if not isinstance(picked, list) or any(c not in model["classes"] for c in picked):
                    raise ValueError("Alert classes must be classes of this detector.")
                updated["alert_classes"] = list(dict.fromkeys(picked))
            if "threshold" in changes:
                try:
                    threshold = float(changes["threshold"])
                except (TypeError, ValueError):
                    raise ValueError("Threshold must be a number.") from None
                if not 0.05 <= threshold <= 0.95:
                    raise ValueError("Threshold must be between 0.05 and 0.95.")
                updated["threshold"] = round(threshold, 3)
            if "active_version" in changes:
                try:
                    version = int(changes["active_version"])
                except (TypeError, ValueError):
                    raise ValueError("Unknown version.") from None
                if version not in [v["version"] for v in model["versions"]]:
                    raise ValueError("Unknown version.")
                updated["active_version"] = version
                remembered = next(v for v in model["versions"] if v["version"] == version).get("threshold")
                if "threshold" not in changes and remembered:
                    updated["threshold"] = remembered
                self._loaded.pop(model_id, None)  # load the chosen version next check
            self._models[model_id] = updated
            try:
                self._save_registry()
            except OSError:
                self._models[model_id] = model
                raise
            self._forget(model_id)
            return json.loads(json.dumps(updated))

    def set_sensitivity(self, model_id, level):
        with self._lock:
            if model_id not in self._models:
                raise KeyError(model_id)
            self._levels[model_id] = level
            self._forget(model_id)

    def rule(self, model):
        """(alert score, checks needed, checks looked at) for a detector at its sensitivity."""
        level = self._levels.get(model["id"], "normal")
        if level == "low":
            return min(0.95, model["threshold"] + 0.10), self.confirm + 1, self.window + 1
        if level == "high":
            return max(0.05, model["threshold"] - 0.10), self.confirm, self.window
        return model["threshold"], self.confirm, self.window

    def delete_model(self, model_id):
        with self._lock:
            if model_id not in self._models:
                raise KeyError(model_id)
            del self._models[model_id]
            self._save_registry()
            self._loaded.pop(model_id, None)
            self._levels.pop(model_id, None)
            self._forget(model_id)
        shutil.rmtree(os.path.join(self.folder, model_id), ignore_errors=True)

    def _forget(self, model_id):
        for mapping in (self._results, self._history):
            for key in [k for k in mapping if k[1] == model_id]:
                mapping.pop(key, None)

    # ------------------------------------------------------------ live use
    def _active(self):
        return [m for m in self._models.values() if m["enabled"] and m.get("active_version")]

    def update(self, camera_id, frame, now=None):
        if not self.enabled or frame is None:
            return
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._active():
                return
            if now - self._last_check.get(camera_id, -1e9) < self.interval:
                return
            self._last_check[camera_id] = now
            self._pending[camera_id] = (frame.copy(), now)
            self._start_worker()
            self._lock.notify()

    def _start_worker(self):
        if self._worker is None:
            self._worker = threading.Thread(target=self._run, name="custom-detectors", daemon=True)
            self._worker.start()

    def _model(self, model):
        cached = self._loaded.get(model["id"])
        if cached and cached[0] == model["active_version"]:
            return cached[1] if len(cached) == 2 else None
        try:
            import torch
            from ultralytics import YOLO
            yolo = YOLO(self._weights(model))
            self._device = "gpu" if self.use_gpu and torch.cuda.is_available() else "cpu"
            self._loaded[model["id"]] = (model["active_version"], yolo)
            return yolo
        except Exception as error:
            self._loaded[model["id"]] = (model["active_version"], None, f"{type(error).__name__}: {error}")
            print(f"[CUSTOM] could not load {model['name']}: {error}")
            return None

    def _run(self):
        while True:
            with self._lock:
                while not self._pending:
                    self._lock.wait()
                camera_id = next(iter(self._pending))
                frame, captured_at = self._pending.pop(camera_id)
                models = [dict(m) for m in self._active()]
            for model in models:
                yolo = self._model(model)
                if yolo is None:
                    continue
                version = next((v for v in model["versions"] if v["version"] == model["active_version"]), {})
                try:
                    result = yolo.predict(frame, conf=self.rule(model)[0], imgsz=version.get("imgsz", 640),
                                          device=0 if self._device == "gpu" else "cpu",
                                          half=self._device == "gpu", verbose=False)[0]
                except Exception as error:
                    print(f"[CUSTOM] {model['name']} failed: {type(error).__name__}: {error}")
                    continue
                height, width = frame.shape[:2]
                detections = []
                for box, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                           result.boxes.conf.tolist()):
                    cls = int(cls)
                    if 0 <= cls < len(model["classes"]):
                        x1, y1, x2, y2 = box
                        detections.append({"label": model["classes"][cls], "confidence": round(float(score), 4),
                                           "box": [x1 / width, y1 / height, x2 / width, y2 / height]})
                self.record(camera_id, model, detections, captured_at, frame=frame)

    def record(self, camera_id, model, detections, captured_at, now=None, frame=None):
        now = time.monotonic() if now is None else float(now)
        raised = []
        if self.ignore is not None:
            detections = [d for d in detections if not self.ignore(camera_id, model["id"], d["label"], d["box"])]
        with self._lock:
            key = (camera_id, model["id"])
            previous = self._results.get(key)
            if previous and captured_at - previous["captured_at"] > self.interval * 3 + self.result_ttl:
                for history_key in [k for k in self._history if k[:2] == key]:
                    self._history.pop(history_key, None)  # camera gap: start counting again
            self._results[key] = {"captured_at": captured_at, "detections": detections,
                                  "alert_classes": list(model["alert_classes"]), "name": model["name"]}
            _score, confirm, window = self.rule(model)
            for label in model["alert_classes"]:
                found = [d for d in detections if d["label"] == label]
                history = self._history.setdefault((camera_id, model["id"], label), deque(maxlen=window))
                history.append(bool(found))
                if not found:
                    continue
                best = max(found, key=lambda d: d["confidence"])
                score = best["confidence"]
                if sum(history) < confirm and score < self.strong_score:
                    continue
                alert_key = (camera_id, model["id"], label)
                if now - self._last_alert.get(alert_key, -1e9) < self.cooldown:
                    continue
                self._last_alert[alert_key] = now
                alert = {
                    "id": new_alert_id(), "timestamp": _now_iso(), "camera_id": camera_id, "event_type": "custom_detection",
                    "detector": model["name"], "detector_id": model["id"], "label": label,
                    "score": round(score, 4), "review_only": True,
                    "description": f"{model['name']}: '{label}' seen (score {score:.2f}). Review the camera.",
                }
                self._alerts.append(alert)
                raised.append((alert, label, best["box"]))
        if self.on_alert is not None and frame is not None:
            for alert, label, box in raised:
                self.on_alert(model["id"], alert, frame, label, box)

    def annotate(self, camera_id, frame, now=None):
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            results = [r for (cam, _m), r in self._results.items()
                       if cam == camera_id and now - r["captured_at"] <= self.result_ttl and r["detections"]]
        if not results:
            return frame
        frame = frame.copy()
        height, width = frame.shape[:2]
        for result in results:
            for item in result["detections"]:
                alert = item["label"] in result["alert_classes"]
                colour = (40, 40, 230) if alert else (200, 170, 40)
                x1, y1, x2, y2 = [int(v * s) for v, s in zip(item["box"], (width, height, width, height))]
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(frame, f"{item['label']} {item['confidence']:.2f}", (x1, max(16, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        return frame

    def snapshot(self):
        with self._lock:
            return list(self._alerts)[::-1]

    def status(self):
        with self._lock:
            return {"enabled": self.enabled, "active": len(self._active()), "device": self._device}


def create_default_custom_detectors(config):
    return CustomDetectors(
        os.path.join(config.DATA_DIR, "custom_models"),
        interval=getattr(config, "CUSTOM_DETECTOR_INTERVAL", 1.0),
        cooldown=getattr(config, "CUSTOM_DETECTOR_COOLDOWN", 30.0),
    )
