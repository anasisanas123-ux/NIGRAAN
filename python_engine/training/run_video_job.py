"""Fine-tune the violence model (X3D-M) on a client's clips, in its own process.

    python -m python_engine.training.run_video_job <job_folder>

Starts from NIGRAAN's current violence model, so a few hundred local clips are
enough to adapt it to a new site. Picks the alert threshold that gives the best
F1 on the validation clips, then scores both the old and the new model on the
test clips (never seen in training) so the report shows whether it improved.
Writes progress.json, report.json and best.pt (same format the engine loads).
"""
import copy
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from python_engine.training.run_job import write_json, write_progress  # noqa: E402
from python_engine.training.video_dataset import load_clip  # noqa: E402

MEAN, STD = 0.45, 0.225


def clip_tensor(clip, torch, train=False, rng=None):
    """BGR uint8 (T,H,W,3) -> normalised float tensor (3,T,H,W), with light augmentation for training."""
    if train:
        size = clip.shape[1]
        scale = rng.uniform(0.8, 1.0)
        crop = int(size * scale)
        y, x = rng.integers(0, size - crop + 1), rng.integers(0, size - crop + 1)
        clip = np.stack([cv2.resize(f[y:y + crop, x:x + crop], (size, size)) for f in clip])
        if rng.random() < 0.5:
            clip = clip[:, :, ::-1]
        alpha, beta = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
        clip = np.clip(clip.astype(np.float32) * alpha + beta, 0, 255)
    rgb = clip[..., ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(3, 0, 1, 2)
    return (tensor - MEAN) / STD


class ClipSet:
    def __init__(self, folder, items, train):
        self.folder, self.items, self.train = folder, items, train
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        import torch
        item = self.items[index]
        clip = load_clip(os.path.join(self.folder, item["file"]))
        return clip_tensor(clip, torch, self.train, self.rng), item["label"]


def scores(model, loader, torch, device):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda"):
        for inputs, target in loader:
            logits = model(inputs.to(device, non_blocking=True)).float()
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(target.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def metrics_at(probabilities, labels, threshold):
    predicted = probabilities >= threshold
    truth = labels == 1
    tp, fp = int((predicted & truth).sum()), int((predicted & ~truth).sum())
    fn, tn = int((~predicted & truth).sum()), int((~predicted & ~truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": round(float(threshold), 2), "accuracy": round((tp + tn) / max(1, len(labels)), 4),
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def best_threshold(probabilities, labels):
    candidates = np.round(np.arange(0.2, 0.81, 0.05), 2)
    results = {t: metrics_at(probabilities, labels, t) for t in candidates}
    best_f1 = max(r["f1"] for r in results.values())

    def order(t):
        calm = results[t]["confusion"]["fp"] + results[t]["confusion"]["tn"]
        too_many = max(0.0, results[t]["confusion"]["fp"] / max(1, calm) - 0.05)
        return -too_many, results[t]["f1"], -abs(t - 0.5)
    # At most 1 in 20 calm clips may trigger, unless that would miss most fights.
    return max([t for t in candidates if results[t]["f1"] >= 0.8 * best_f1], key=order)


def video_verdict(f1):
    if f1 >= 0.85:
        return "good", "Ready to deploy."
    if f1 >= 0.7:
        return "usable", "Works, but expect some missed fights or false alarms. More clips from your cameras will help."
    return "weak", "Not reliable yet. Add more clips (especially from your own cameras) and train again."


def main(job_folder):
    job = json.load(open(os.path.join(job_folder, "job.json"), encoding="utf-8"))
    progress_path = os.path.join(job_folder, "progress.json")
    progress = {"state": "starting", "epoch": 0, "epochs": int(job["epochs"]), "fraction": 0.0, "history": []}
    write_progress(progress_path, progress)

    import torch
    from torch.utils.data import DataLoader
    from python_engine.violence_classifier import ViolenceClassifier

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    torch_module, model, device = ViolenceClassifier(job["base_checkpoint"])._load_model(device_name)
    model.blocks[5].activation = None  # train on raw scores; the engine adds softmax back
    progress["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    folder = job["dataset_dir"]
    clips = json.load(open(os.path.join(folder, "clips.json"), encoding="utf-8"))
    split = {name: [c for c in clips if c["split"] == name] for name in ("train", "val", "test")}
    eval_split = "test" if split["test"] else "val"
    wrong = []
    if job.get("use_normal") and job.get("normal_dir"):  # alerts the client marked as wrong: calm scenes
        from python_engine.training.normal_pictures import wrong_violence_clips
        wrong = wrong_violence_clips(job["normal_dir"])[-max(1, len(split["train"]) // 2):]
        split["train"] += [{"file": os.path.abspath(path), "label": 0, "split": "train"} for path in wrong]
    workers = int(job.get("workers", 2))
    make = lambda items, train: DataLoader(ClipSet(folder, items, train), batch_size=int(job["batch"]),
                                           shuffle=train, num_workers=workers, pin_memory=device.type == "cuda",
                                           drop_last=train and len(items) > int(job["batch"]),
                                           persistent_workers=workers > 0)
    train_loader, val_loader = make(split["train"], True), make(split["val"], False)
    eval_loader = val_loader if eval_split == "val" else make(split["test"], False)

    progress["state"] = "evaluating_baseline"
    write_progress(progress_path, progress)
    base_probabilities, eval_labels = scores(model, eval_loader, torch, device)
    baseline = metrics_at(base_probabilities, eval_labels, float(job.get("baseline_threshold", 0.4)))

    counts = np.bincount([c["label"] for c in split["train"]], minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(job.get("lr", 1e-4)), weight_decay=0.01)
    epochs = int(job["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(train_loader)))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    best = {"f1": -1.0}
    patience, stale = max(3, int(job.get("patience", 4))), 0
    started = time.monotonic()
    last_write = 0.0

    for epoch in range(epochs):
        model.train()
        for step, (inputs, target) in enumerate(train_loader):
            inputs, target = inputs.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = loss_fn(model(inputs).float(), target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            now = time.monotonic()
            if now - last_write > 2:
                last_write = now
                done = epoch + (step + 1) / max(1, len(train_loader))
                progress.update(state="training", epoch=epoch + 1, fraction=round(done / epochs, 4),
                                elapsed_s=round(now - started),
                                eta_s=max(0, round((now - started) / done * (epochs - done))) if done >= 1 else None)
                write_progress(progress_path, progress)
        probabilities, labels = scores(model, val_loader, torch, device)
        threshold = best_threshold(probabilities, labels)
        result = metrics_at(probabilities, labels, threshold)
        progress["history"].append({"epoch": epoch + 1, "f1": result["f1"], "accuracy": result["accuracy"],
                                    "precision": result["precision"], "recall": result["recall"]})
        if result["f1"] > best["f1"]:
            best = {"f1": result["f1"], "threshold": float(threshold), "epoch": epoch + 1,
                    "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})}
            stale = 0
        else:
            stale += 1
        elapsed = time.monotonic() - started
        progress.update(state="training", epoch=epoch + 1, fraction=round((epoch + 1) / epochs, 4),
                        elapsed_s=round(elapsed), eta_s=max(0, round(elapsed / (epoch + 1) * (epochs - epoch - 1))))
        write_progress(progress_path, progress)
        if stale >= patience:
            break

    progress.update(state="evaluating", fraction=1.0)
    write_progress(progress_path, progress)
    model.load_state_dict(best["state"])
    probabilities, labels = scores(model, eval_loader, torch, device)
    final = metrics_at(probabilities, labels, best["threshold"])
    level, advice = video_verdict(final["f1"])
    checkpoint = {
        "model": best["state"],
        "chosen_config": {"name": "nigraan_finetune", "model": "x3d_m", "frames": 16, "threshold": best["threshold"]},
        "hyper_params": {"dropout": 0.3, "num_frames": 16, "frame_size": 224, "epochs": epochs,
                         "lr": float(job.get("lr", 1e-4)), "batch": int(job["batch"])},
        "final_metrics": {k: final[k] for k in ("accuracy", "precision", "recall", "f1")},
        "best_epoch": best["epoch"], "dataset": job.get("dataset_name"),
    }
    torch.save(checkpoint, os.path.join(job_folder, "best.pt"))
    report = {
        "type": "violence", "normal_pictures": {"footage": 0, "wrong_alerts": len(wrong)}, "split": eval_split, **final, "baseline": baseline,
        "improvement_f1": round(final["f1"] - baseline["f1"], 4), "verdict": level, "advice": advice,
        "best_epoch": best["epoch"], "epochs_run": len(progress["history"]),
        "train_seconds": round(time.monotonic() - started), "eval_clips": int(len(labels)),
    }
    write_json(os.path.join(job_folder, "report.json"), report)
    progress.update(state="done", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_progress(progress_path, progress)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
