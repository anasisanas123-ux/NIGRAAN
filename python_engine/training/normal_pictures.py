"""Pictures that show nothing special, for the self-trainer.

Most false alerts of a self-trained detector come from never having seen what
the cameras show on an ordinary day. Two sources, both kept on this PC:
  - data/normal_footage/  recorded on request from the Training tab
  - data/alert_feedback/  alerts the operator marked as wrong
The last third of each recording is never trained on. A finished detector is run
over it with the live alert rule, so the report can say how many false alerts to expect.
"""
import json
import os
import random
import re
import shutil
from collections import deque

SESSION = re.compile(r"^nf-[0-9]{14}-(?P<camera>[A-Za-z0-9_-]{1,40})$")
TRAIN_PART = 2 / 3
EVERY = 3              # one picture a second: neighbours are nearly the same
MAX_SHARE = 1 / 3      # of all training pictures
SAME_THING = {"gun": "gun", "pistol": "gun", "handgun": "gun", "rifle": "gun", "weapon": "gun", "knife": "knife"}


def plain_name(label):
    name = re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()
    return SAME_THING.get(name, name)


def sessions(data_dir):
    """[(name, camera, pictures in order)] of the recorded normal footage."""
    root = os.path.join(data_dir, "normal_footage")
    found = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        match = SESSION.match(name)
        if match:
            folder = os.path.join(root, name)
            pictures = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".jpg")]
            if pictures:
                found.append((name, match["camera"], pictures))
    return found


def split_footage(data_dir):
    """(pictures to learn from, [(camera, pictures for the trial run)])."""
    learn, trial = [], []
    for _name, camera, pictures in sessions(data_dir):
        cut = int(len(pictures) * TRAIN_PART)
        learn += pictures[:cut:EVERY]
        trial.append((camera, pictures[cut:]))
    return learn, trial


def wrong_alerts(data_dir):
    """Details of every alert the operator marked as wrong."""
    folder = os.path.join(data_dir, "alert_feedback", "alerts")
    items = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                details = json.load(handle)
        except (OSError, ValueError):
            continue
        if isinstance(details, dict) and details.get("wrong") is True:
            items.append({**details, "path": os.path.join(folder, name[:-5])})
    return items


def wrong_pictures(data_dir, classes):
    names = {plain_name(c) for c in classes}
    return [a["path"] + ".jpg" for a in wrong_alerts(data_dir)
            if a.get("label") and plain_name(a["label"]) in names and os.path.isfile(a["path"] + ".jpg")]


def wrong_violence_clips(data_dir):
    return [a["path"] + ".clip" for a in wrong_alerts(data_dir)
            if a.get("detector") == "violence" and os.path.isfile(a["path"] + ".clip")]


def available(data_dir):
    """Counts for the training form."""
    learn, trial = split_footage(data_dir)
    labels = {}
    for alert in wrong_alerts(data_dir):
        key = "violence" if alert.get("detector") == "violence" else plain_name(alert.get("label") or "")
        labels[key] = labels.get(key, 0) + 1
    return {"footage": len(learn), "trial_minutes": round(sum(len(p) for _c, p in trial) / 60, 1),
            "wrong_alerts": labels}


def add_normal_pictures(data_dir, classes, out_dir, train_count, seed=0):
    """Copy them to out_dir/images (no label file = nothing here). Returns {"footage", "wrong_alerts"}."""
    limit = max(1, round(train_count * MAX_SHARE / (1 - MAX_SHARE)))
    wrong = wrong_pictures(data_dir, classes)[-limit:]  # the real mistakes first
    footage = split_footage(data_dir)[0]
    random.Random(seed).shuffle(footage)
    footage = footage[:max(0, limit - len(wrong))]
    if wrong or footage:
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(out_dir, kind), exist_ok=True)
        for index, path in enumerate(wrong + footage):
            shutil.copyfile(path, os.path.join(out_dir, "images", f"normal_{index}.jpg"))
    return {"footage": len(footage), "wrong_alerts": len(wrong)}


def count_alerts(checks, threshold, confirm=2, window=4, cooldown=30):
    """Alerts the live rule would raise. checks: one {class: best score} per second."""
    history, last, alerts = {}, {}, {}
    for second, scores in enumerate(checks):
        for label in set(history) | set(scores):
            recent = history.setdefault(label, deque(maxlen=window))
            recent.append(scores.get(label, 0) >= threshold)
            if recent[-1] and sum(recent) >= confirm and second - last.get(label, -cooldown) >= cooldown:
                last[label] = second
                alerts[label] = alerts.get(label, 0) + 1
    return alerts


def trial_run(predict, trial, threshold, alert_classes):
    """Run a detector over held-back normal footage. predict(path) -> {class: best score}."""
    seconds, normal, strict = 0, {}, {}
    for _camera, pictures in trial:
        checks = []
        for path in pictures:
            if os.path.isfile(path):
                checks.append({k: v for k, v in predict(path).items() if k in alert_classes})
        seconds += len(checks)
        for totals, found in ((normal, count_alerts(checks, threshold)),
                              (strict, count_alerts(checks, min(0.95, threshold + 0.10), 3, 5))):
            for label, count in found.items():
                totals[label] = totals.get(label, 0) + count
    if not seconds:
        return None
    return {"minutes": round(seconds / 60, 1), "false_alerts": sum(normal.values()), "by_class": normal,
            "false_alerts_low": sum(strict.values())}
