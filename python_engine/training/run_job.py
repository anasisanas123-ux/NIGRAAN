"""Run one training job in its own process (so it can be cancelled and frees the GPU).

    python -m python_engine.training.run_job <job_folder>

Reads <job_folder>/job.json, fine-tunes a YOLO model on the dataset, keeps
<job_folder>/progress.json up to date, then evaluates the best weights on the
test split (or the validation split if there is none) and writes
<job_folder>/report.json and <job_folder>/best.pt.
"""
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def write_json(path, data, retries=40):
    """Atomic write. On Windows the replace fails while another process is reading
    the file (the trainer polls progress.json), so retry for up to ~2 s."""
    temp = f"{path}.{os.getpid()}.tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    for attempt in range(retries):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.05)


def write_progress(path, data):
    """Progress is informational: never let a failed update stop training."""
    try:
        write_json(path, data)
    except OSError as error:
        print(f"[progress] not updated: {error}", flush=True)


def _metric(metrics, *keys):
    for key in keys:
        if key in metrics:
            try:
                return round(float(metrics[key]), 4)
            except (TypeError, ValueError):
                return None
    return None


def verdict(map50):
    if map50 is None:
        return "unknown", "No score was produced."
    if map50 >= 0.75:
        return "good", "Ready to deploy."
    if map50 >= 0.5:
        return "usable", "Works, but expect misses and some false alarms. More varied images will help."
    return "weak", "Not reliable yet. Add more labelled images (especially from your own cameras) and train again."


def evaluation_report(results, names, split):
    """Turn an Ultralytics validation result into a plain report."""
    box = results.box
    per_class = []
    indices = [int(i) for i in getattr(box, "ap_class_index", [])]
    for position, cls in enumerate(indices):
        per_class.append({
            "class": names[cls] if cls < len(names) else str(cls),
            "precision": round(float(box.p[position]), 4),
            "recall": round(float(box.r[position]), 4),
            "map50": round(float(box.ap50[position]), 4),
            "map50_95": round(float(box.ap[position]), 4),
        })
    seen = {item["class"] for item in per_class}
    for name in names:
        if name not in seen:
            per_class.append({"class": name, "precision": None, "recall": None, "map50": None,
                              "map50_95": None, "note": f"no examples in the {split} split"})
    map50 = round(float(box.map50), 4)
    level, advice = verdict(map50)
    speed = getattr(results, "speed", {}) or {}
    return {
        "split": split,
        "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
        "map50": map50, "map50_95": round(float(box.map), 4),
        "per_class": per_class, "verdict": level, "advice": advice,
        "inference_ms": round(float(speed.get("inference", 0.0)), 2),
    }


def best_threshold(results, default=0.5):
    """The alert score that balances misses and false alarms best on the validation pictures."""
    try:
        import numpy as np
        curve = np.asarray(results.box.f1_curve, dtype=float)
        scores = np.asarray(results.box.px, dtype=float)
        mean = curve.mean(axis=0)
        if mean.size == 0 or mean.shape != scores.shape or not np.isfinite(mean).all() or mean.max() <= 0:
            return default
        return round(float(min(0.70, max(0.20, scores[int(mean.argmax())]))), 2)
    except (AttributeError, TypeError, ValueError):
        return default


def picture_accuracy(found, expected):
    """Plain accuracy: was each picture judged correctly (something there / nothing there)?

    When both kinds exist, each counts for half, so a dataset with few empty
    pictures cannot hide false alarms. found and expected are lists of booleans.
    """
    with_object = [f for f, e in zip(found, expected) if e]
    empty = [not f for f, e in zip(found, expected) if not e]
    parts = [sum(group) / len(group) for group in (with_object, empty) if group]
    return {"accuracy": round(sum(parts) / len(parts), 4) if parts else None,
            "pictures_with_object": len(with_object), "found": sum(with_object),
            "pictures_empty": len(empty), "false_alarms": len(empty) - sum(empty)}


def split_dirs(data_yaml, split):
    import yaml
    data = yaml.safe_load(open(data_yaml, encoding="utf-8"))
    root = data.get("path") or os.path.dirname(data_yaml)
    if not os.path.isabs(root):
        root = os.path.join(os.path.dirname(data_yaml), root)
    value = data.get(split) or []
    return data, [p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))
                  for p in ([value] if isinstance(value, str) else value)]


def training_yaml(job, job_folder):
    """The dataset plus security-camera style copies. Falls back to the plain dataset."""
    if not job.get("camera_copies", True):
        return job["data_yaml"], 0
    try:
        import yaml
        from python_engine.training.camera_copies import add_camera_copies
        data, train = split_dirs(job["data_yaml"], "train")
        extra = os.path.join(job_folder, "camera_copies")
        made = add_camera_copies(train, extra)
        if not made:
            return job["data_yaml"], 0
        data.pop("path", None)
        data["train"] = train + [os.path.join(extra, "images")]
        for split in ("val", "test"):
            if data.get(split):
                data[split] = split_dirs(job["data_yaml"], split)[1]
        path = os.path.join(job_folder, "data.yaml")
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False)
        return path, made
    except Exception as error:  # extra pictures are a bonus, never a reason to fail
        print(f"[camera copies] not used: {type(error).__name__}: {error}", flush=True)
        return job["data_yaml"], 0


def main(job_folder):
    job = json.load(open(os.path.join(job_folder, "job.json"), encoding="utf-8"))
    progress_path = os.path.join(job_folder, "progress.json")
    progress = {"state": "starting", "epoch": 0, "epochs": int(job["epochs"]), "fraction": 0.0,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "history": []}
    write_progress(progress_path, progress)

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    progress["device"] = torch.cuda.get_device_name(0) if device == 0 else "CPU"
    # Base weights (and Ultralytics' own check files) are downloaded into data/models once.
    os.makedirs(job["models_dir"], exist_ok=True)
    os.chdir(job["models_dir"])
    batch = int(job["batch"])
    if device == 0 and batch > 8 and torch.cuda.mem_get_info()[0] < 5.5e9:
        batch = 8  # the live cameras are using the same graphics card
    data_yaml, copies = training_yaml(job, job_folder)
    model = YOLO(os.path.join(job["models_dir"], job["base_model"]))
    started = time.monotonic()
    last_write = [0.0]

    batches_done = [0]  # Ultralytics does not expose the batch number to callbacks

    def on_epoch_start(trainer):
        batches_done[0] = 0

    def on_batch_end(trainer):
        batches_done[0] += 1
        now = time.monotonic()
        if now - last_write[0] < 2:
            return
        last_write[0] = now
        batches = max(1, len(trainer.train_loader))
        done = trainer.epoch + min(1.0, batches_done[0] / batches)
        _update(trainer, done)

    def on_epoch_end(trainer):
        metrics = dict(trainer.metrics or {})
        history = progress["history"]
        epoch = min(trainer.epoch + 1, trainer.epochs)
        if history and history[-1]["epoch"] >= epoch:
            return  # Ultralytics repeats this callback for its final validation of best.pt
        history.append({
            "epoch": epoch,
            "map50": _metric(metrics, "metrics/mAP50(B)"),
            "map50_95": _metric(metrics, "metrics/mAP50-95(B)"),
            "precision": _metric(metrics, "metrics/precision(B)"),
            "recall": _metric(metrics, "metrics/recall(B)"),
        })
        _update(trainer, epoch)

    def _update(trainer, done):
        elapsed = time.monotonic() - started
        progress.update(state="training", epoch=min(trainer.epoch + 1, trainer.epochs),
                        epochs=trainer.epochs, fraction=round(min(1.0, done / trainer.epochs), 4),
                        elapsed_s=round(elapsed),
                        # the first epoch includes start-up, so its estimate would be far off
                        eta_s=max(0, round(elapsed / done * (trainer.epochs - done))) if done >= 1 else None)
        write_progress(progress_path, progress)

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    model.train(
        data=data_yaml, epochs=int(job["epochs"]), imgsz=int(job["imgsz"]), batch=batch,
        patience=int(job.get("patience", 20)), device=device, project=job_folder, name="run", exist_ok=True,
        plots=False, workers=int(job.get("workers", 2)), seed=0, deterministic=False, verbose=False,
    )
    best = os.path.join(job_folder, "run", "weights", "best.pt")
    if not os.path.isfile(best):
        best = os.path.join(job_folder, "run", "weights", "last.pt")
    shutil.copyfile(best, os.path.join(job_folder, "best.pt"))

    progress.update(state="evaluating", fraction=1.0)
    write_progress(progress_path, progress)
    names = list(job["classes"])
    split = "test" if job.get("has_test_split") else "val"
    trained = YOLO(os.path.join(job_folder, "best.pt"))
    check = dict(data=job["data_yaml"], imgsz=int(job["imgsz"]), batch=batch, device=device, plots=False,
                 verbose=False, project=job_folder, name="eval", exist_ok=True)
    # The alert score is chosen on the validation pictures and then judged on the test pictures.
    threshold = best_threshold(trained.val(split="val", **check))
    results = trained.val(split=split, **check)
    report = evaluation_report(results, names, split)
    report["suggested_threshold"] = threshold
    report["camera_copies"] = copies
    report.update(check_pictures(trained, job, split, threshold, device))
    report["train_seconds"] = round(time.monotonic() - started)
    report["epochs_run"] = len(progress["history"])
    write_json(os.path.join(job_folder, "report.json"), report)
    progress.update(state="done", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_progress(progress_path, progress)


def check_pictures(model, job, split, threshold, device, limit=2000):
    from python_engine.training.camera_copies import IMAGE_TYPES, label_path
    import random
    pictures = sorted(os.path.join(folder, name) for folder in split_dirs(job["data_yaml"], split)[1]
                      for name in os.listdir(folder) if name.lower().endswith(IMAGE_TYPES))
    random.Random(0).shuffle(pictures)
    found, expected = [], []
    for path in pictures[:limit]:
        labels = label_path(path)
        result = model.predict(path, conf=threshold, imgsz=int(job["imgsz"]), device=device, verbose=False)[0]
        found.append(len(result.boxes) > 0)
        expected.append(os.path.isfile(labels) and os.path.getsize(labels) > 0)
    return picture_accuracy(found, expected)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
