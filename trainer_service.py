"""Custom detector trainer. The dashboard starts it on demand on this PC; it can
also run on another (GPU) machine:

    # on this PC (what the dashboard does)
    .\\venv\\Scripts\\python.exe trainer_service.py
    # on a training machine, reachable from the dashboard PC
    set TRAINER_HOST=0.0.0.0& set TRAINER_TOKEN=<long random secret>& python trainer_service.py

then set TRAINER_URL=http://<machine>:5003 and the same TRAINER_TOKEN in the
dashboard's .env. Listening beyond this PC without a token is refused.

  GET    /health                      {"ready", "device", "busy_job"}
  POST   /datasets                    raw zip body, X-Dataset-Name header -> import (async)
  GET    /datasets                    imported, importing and failed datasets
  DELETE /datasets/<id>
  POST   /jobs     {dataset_id, name, base_model, epochs, imgsz, batch}
  GET    /jobs                        all jobs with progress
  GET    /jobs/<id>                   one job with progress and evaluation report
  POST   /jobs/<id>/cancel
  DELETE /jobs/<id>
  GET    /jobs/<id>/weights           the trained best.pt
"""
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import config  # noqa: E402
from flask import Flask, request, send_file  # noqa: E402

from python_engine.training.dataset import DatasetError, import_dataset  # noqa: E402
from python_engine.custom_detectors import default_alert_classes  # noqa: E402
from python_engine.training import normal_pictures  # noqa: E402
from python_engine.training.video_dataset import import_video_dataset  # noqa: E402

TRAINING_DIR = os.path.join(config.DATA_DIR, "training")
DATASETS_DIR = os.path.join(TRAINING_DIR, "datasets")
JOBS_DIR = os.path.join(TRAINING_DIR, "jobs")
INCOMING_DIR = os.path.join(TRAINING_DIR, "incoming")
MODELS_DIR = os.path.join(config.DATA_DIR, "models")
MAX_UPLOAD = int(os.environ.get("TRAINER_MAX_UPLOAD_MB", "8192")) * 1048576
BASE_MODELS = {
    "yolo11n.pt": "YOLO11 nano: fastest, good for live cameras",
    "yolo11s.pt": "YOLO11 small: more accurate, about 2x slower",
    "yolov8s.pt": "YOLOv8 small: the model NIGRAAN already uses for people",
}
# Offered only when installed: retrains NIGRAAN's own gun/knife detector, so a
# weapons dataset starts from a model that already knows guns and knives.
WEAPON_BASE = "weapon_gun_knife_yolo11n.pt"
WEAPON_BASE_LABEL = "NIGRAAN weapon model (gun, knife): improve the built-in detector"


def base_models():
    models = dict(BASE_MODELS)
    if os.path.isfile(os.path.join(MODELS_DIR, WEAPON_BASE)):
        models[WEAPON_BASE] = WEAPON_BASE_LABEL
    return models
VIOLENCE_BASE = "nigraan-violence"  # fine-tune the current violence model
DATASET_TYPES = ("detection", "violence")
IMAGE_SIZES = (320, 416, 512, 640, 768, 960)
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
TOKEN = os.environ.get("TRAINER_TOKEN", "")
VIOLENCE_CHECKPOINT = getattr(config, "VIOLENCE_MODEL_PATH",
                              os.path.join(config.DATA_DIR, "models", "violence_rwf2000_x3d_m.pt"))
RUNNERS = {"detection": "python_engine.training.run_job", "violence": "python_engine.training.run_video_job"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
lock = threading.RLock()
imports = {}          # dataset id -> {"state": "importing"|"error", "name", "error"}
processes = {}        # job id -> subprocess.Popen
wake = threading.Event()


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    for attempt in range(40):  # Windows: retry while another reader has the file open
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05)


def new_id(prefix):
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def fail(message, status=400):
    return {"success": False, "error": message}, status


@app.before_request
def check_token():
    if request.path == "/health" and not TOKEN:
        return None
    if TOKEN and not hmac.compare_digest(request.headers.get("X-Trainer-Token", ""), TOKEN):
        return fail("Wrong or missing trainer token.", 401)
    return None


@app.get("/health")
def health():
    device = "CPU (training will be very slow)"
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            device = f"{torch.cuda.get_device_name(0)} ({total / 1073741824:.0f} GB)"
    except Exception:
        pass
    with lock:
        busy = next(iter(processes), None)
    return {"ready": True, "device": device, "busy_job": busy, "base_models": base_models(),
            "image_sizes": list(IMAGE_SIZES), "normal": normal_pictures.available(config.DATA_DIR)}


# ------------------------------------------------------------------ datasets
def dataset_folder(dataset_id):
    if not SAFE_ID.match(dataset_id or ""):
        raise DatasetError("Invalid dataset ID.")
    return os.path.join(DATASETS_DIR, dataset_id)


def list_datasets():
    items = []
    if os.path.isdir(DATASETS_DIR):
        for entry in sorted(os.listdir(DATASETS_DIR), reverse=True):
            report = read_json(os.path.join(DATASETS_DIR, entry, "report.json"))
            if report:
                items.append({"id": entry, "state": "ready", "type": "detection", **report,
                              "normal_is_safe": normal_is_safe(report.get("classes"))})
    with lock:
        pending = [{"id": key, **value} for key, value in imports.items()]
    return pending + items


def _import(dataset_id, zip_path, name, kind="detection"):
    try:
        if kind == "violence":
            import_video_dataset(zip_path, dataset_folder(dataset_id), name)
        else:
            import_dataset(zip_path, dataset_folder(dataset_id), name)
        with lock:
            imports.pop(dataset_id, None)
    except DatasetError as error:
        with lock:
            imports[dataset_id] = {"state": "error", "name": name, "type": kind, "error": str(error)}
    except Exception as error:
        traceback.print_exc()
        with lock:
            imports[dataset_id] = {"state": "error", "name": name, "type": kind,
                                   "error": f"Import failed: {type(error).__name__}: {error}"}
    finally:
        try:
            os.remove(zip_path)
        except OSError:
            pass


@app.post("/datasets")
def upload_dataset():
    name = re.sub(r"[\x00-\x1f]", "", request.headers.get("X-Dataset-Name", "")).strip()[:80] or "Dataset"
    kind = request.headers.get("X-Dataset-Type", "detection")
    if kind not in DATASET_TYPES:
        return fail("Dataset type must be 'detection' or 'violence'.")
    os.makedirs(INCOMING_DIR, exist_ok=True)
    dataset_id = new_id("ds")
    handle, zip_path = tempfile.mkstemp(dir=INCOMING_DIR, suffix=".zip")
    size = 0
    try:
        with os.fdopen(handle, "wb") as out:
            while True:
                chunk = request.stream.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise DatasetError(f"The zip is larger than {MAX_UPLOAD // 1048576} MB.")
                out.write(chunk)
        if size < 100:
            raise DatasetError("The upload is empty.")
    except DatasetError as error:
        os.remove(zip_path)
        return fail(str(error))
    except OSError:
        os.remove(zip_path)
        return fail("Could not save the upload.", 500)
    with lock:
        imports[dataset_id] = {"state": "importing", "name": name, "type": kind}
    threading.Thread(target=_import, args=(dataset_id, zip_path, name, kind), daemon=True).start()
    return {"success": True, "data": {"id": dataset_id, "state": "importing", "name": name, "type": kind}}, 202


@app.get("/datasets")
def datasets():
    return {"success": True, "data": list_datasets()}


@app.delete("/datasets/<dataset_id>")
def delete_dataset(dataset_id):
    try:
        folder = dataset_folder(dataset_id)
    except DatasetError as error:
        return fail(str(error))
    with lock:
        if imports.pop(dataset_id, None) is not None and not os.path.isdir(folder):
            return {"success": True}
        for job in list_jobs():
            if job["dataset_id"] == dataset_id and job["state"] in ("queued", "running"):
                return fail("A training job is using this dataset. Cancel it first.", 409)
    if not os.path.isdir(folder):
        return fail("Dataset not found.", 404)
    shutil.rmtree(folder, ignore_errors=True)
    return {"success": True}


# ------------------------------------------------------------------ jobs
def job_folder(job_id):
    if not SAFE_ID.match(job_id or ""):
        raise KeyError(job_id)
    return os.path.join(JOBS_DIR, job_id)


def job_view(job_id, full=False):
    folder = job_folder(job_id)
    job = read_json(os.path.join(folder, "job.json"))
    if not job:
        return None
    status = read_json(os.path.join(folder, "status.json"), {"state": "queued"})
    view = {
        "id": job_id, "name": job["name"], "dataset_id": job["dataset_id"], "dataset_name": job.get("dataset_name"),
        "type": job.get("type", "detection"),
        "base_model": job["base_model"], "epochs": job["epochs"], "imgsz": job["imgsz"], "batch": job["batch"],
        "classes": job["classes"], "created_at": job["created_at"], **status,
        "progress": read_json(os.path.join(folder, "progress.json")),
        "report": read_json(os.path.join(folder, "report.json")),
        "has_weights": os.path.isfile(os.path.join(folder, "best.pt")),
    }
    if not full and view["progress"]:
        view["progress"] = {k: v for k, v in view["progress"].items() if k != "history"}
    return view


def list_jobs():
    if not os.path.isdir(JOBS_DIR):
        return []
    views = [job_view(entry) for entry in sorted(os.listdir(JOBS_DIR), reverse=True) if SAFE_ID.match(entry)]
    return [view for view in views if view]


def set_status(job_id, **status):
    path = os.path.join(job_folder(job_id), "status.json")
    write_json(path, {**read_json(path, {}), **status})


def normal_is_safe(classes):
    return bool(classes) and set(default_alert_classes(classes)) == set(classes)


@app.post("/jobs")
def create_job():
    body = request.get_json(silent=True) or {}
    try:
        folder = dataset_folder(str(body.get("dataset_id", "")))
    except DatasetError as error:
        return fail(str(error))
    report = read_json(os.path.join(folder, "report.json"))
    if not report:
        return fail("Dataset not found or still importing.", 404)
    kind = report.get("type", "detection")
    violence = kind == "violence"
    base = VIOLENCE_BASE if violence else body.get("base_model", "yolo11s.pt")
    if not violence and base not in base_models():
        return fail("Choose one of the listed base models.")
    try:
        epochs = int(body.get("epochs", 12 if violence else 40))
        imgsz = 224 if violence else int(body.get("imgsz", 640))
        batch = int(body.get("batch", 4 if violence else 16))
    except (TypeError, ValueError):
        return fail("Epochs, image size and batch must be numbers.")
    if not 1 <= epochs <= 300:
        return fail("Epochs must be between 1 and 300.")
    if violence and not os.path.isfile(VIOLENCE_CHECKPOINT):
        return fail("The current violence model is not installed on the trainer, so it cannot be fine-tuned.")
    if not violence and imgsz not in IMAGE_SIZES:
        return fail(f"Image size must be one of {', '.join(map(str, IMAGE_SIZES))}.")
    if not 1 <= batch <= 64:
        return fail("Batch must be between 1 and 64.")
    name = re.sub(r"[\x00-\x1f]", "", str(body.get("name") or report["name"])).strip()[:80] or report["name"]
    job_id = new_id("job")
    job = {
        "name": name, "dataset_id": os.path.basename(folder), "dataset_name": report["name"],
        "data_yaml": os.path.join(folder, "data.yaml"), "classes": report["classes"],
        "has_test_split": bool(report.get("has_test_split")), "base_model": base, "epochs": epochs,
        "imgsz": imgsz, "batch": batch, "patience": max(10, epochs // 4), "workers": 2,
        "models_dir": MODELS_DIR, "created_at": now_iso(), "type": kind, "dataset_dir": folder,
    }
    # Footage of an ordinary day only shows "nothing" for detectors of unusual things. A
    # hard hat detector would unlearn hard hats from it, so there it must be asked for.
    use_normal = body.get("use_normal")
    if not isinstance(use_normal, bool):
        use_normal = violence or normal_is_safe(report["classes"])
    job.update(use_normal=use_normal, normal_dir=config.DATA_DIR)
    if violence:
        job.update(base_checkpoint=VIOLENCE_CHECKPOINT, patience=4,
                   baseline_threshold=float(getattr(config, "VIOLENCE_MODEL_THRESHOLD", 0.4)))
    write_json(os.path.join(job_folder(job_id), "job.json"), job)
    set_status(job_id, state="queued")
    wake.set()
    return {"success": True, "data": job_view(job_id)}, 201


@app.get("/jobs")
def jobs():
    return {"success": True, "data": list_jobs()}


@app.get("/jobs/<job_id>")
def get_job(job_id):
    try:
        view = job_view(job_id, full=True)
    except KeyError:
        view = None
    return {"success": True, "data": view} if view else fail("Job not found.", 404)


@app.post("/jobs/<job_id>/cancel")
def cancel_job(job_id):
    try:
        view = job_view(job_id)
    except KeyError:
        view = None
    if not view:
        return fail("Job not found.", 404)
    with lock:
        if view["state"] == "queued":
            set_status(job_id, state="cancelled", finished_at=now_iso())
        elif view["state"] == "running":
            set_status(job_id, cancel=True)
            stop_process(processes.get(job_id))
        else:
            return fail("The job has already finished.", 409)
    return {"success": True, "data": job_view(job_id)}


@app.delete("/jobs/<job_id>")
def delete_job(job_id):
    try:
        view = job_view(job_id)
    except KeyError:
        view = None
    if not view:
        return fail("Job not found.", 404)
    if view["state"] in ("queued", "running"):
        return fail("Cancel the job before deleting it.", 409)
    shutil.rmtree(job_folder(job_id), ignore_errors=True)
    return {"success": True}


@app.get("/jobs/<job_id>/weights")
def job_weights(job_id):
    try:
        path = os.path.join(job_folder(job_id), "best.pt")
    except KeyError:
        return fail("Job not found.", 404)
    if not os.path.isfile(path):
        return fail("This job has no trained weights.", 404)
    return send_file(path, mimetype="application/octet-stream", as_attachment=True, download_name=f"{job_id}.pt")


# ------------------------------------------------------------------ runner
def stop_process(process):
    if not process or process.poll() is not None:
        return
    if os.name == "nt":  # also stops the data-loader worker processes
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.terminate()


def _log_tail(path, lines=12):
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()[-6000:]
    except OSError:
        return ""
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).replace("\r", "\n")
    return "\n".join([line for line in text.splitlines() if line.strip()][-lines:])


def _explain(tail):
    if "out of memory" in tail.lower():
        return "The GPU ran out of memory. Lower the batch size or image size and try again."
    return "Training stopped with an error. Last lines of the log:\n" + tail


def run_job(job_id):
    folder = job_folder(job_id)
    log_path = os.path.join(folder, "train.log")
    set_status(job_id, state="running", started_at=now_iso())
    with open(log_path, "a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", RUNNERS[read_json(os.path.join(folder, "job.json"), {}).get("type", "detection")],
             folder],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with lock:
            processes[job_id] = process
        code = process.wait()
    with lock:
        processes.pop(job_id, None)
    status = read_json(os.path.join(folder, "status.json"), {})
    if status.get("cancel"):
        set_status(job_id, state="cancelled", finished_at=now_iso())
    elif code == 0 and os.path.isfile(os.path.join(folder, "report.json")):
        set_status(job_id, state="done", finished_at=now_iso())
    else:
        set_status(job_id, state="error", finished_at=now_iso(), error=_explain(_log_tail(log_path)))


def runner():
    while True:
        queued = sorted((job for job in list_jobs() if job["state"] == "queued"), key=lambda job: job["created_at"])
        if not queued:
            wake.wait(5)
            wake.clear()
            continue
        try:
            run_job(queued[0]["id"])
        except Exception as error:
            traceback.print_exc()
            set_status(queued[0]["id"], state="error", error=f"{type(error).__name__}: {error}", finished_at=now_iso())


def recover():
    """A job that was running when the service stopped cannot be resumed."""
    for job in list_jobs():
        if job["state"] == "running":
            set_status(job["id"], state="error", finished_at=now_iso(),
                       error="The trainer was stopped while this job was running. Start it again.")
    shutil.rmtree(INCOMING_DIR, ignore_errors=True)
    if os.path.isdir(DATASETS_DIR):  # half-finished imports
        for entry in os.listdir(DATASETS_DIR):
            if entry.endswith((".unpacking", ".unpacking.out")):
                shutil.rmtree(os.path.join(DATASETS_DIR, entry), ignore_errors=True)


def main():
    host = os.environ.get("TRAINER_HOST", "127.0.0.1")
    port = int(os.environ.get("TRAINER_PORT", "5003"))
    if host not in ("127.0.0.1", "localhost", "::1") and len(TOKEN) < 16:
        sys.exit("Refusing to listen beyond this PC without TRAINER_TOKEN (16+ characters).")
    recover()
    threading.Thread(target=runner, name="trainer", daemon=True).start()
    print(f"Trainer ready on {host}:{port}", flush=True)
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
