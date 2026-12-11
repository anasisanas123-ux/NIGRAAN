"""Import a violence / non-violence video dataset from a zip file.

Layout: one folder per class, optionally inside train/val/test folders (the
RWF-2000 layout works as is), for example::

    Fight/clip001.mp4 ...        NonFight/clip101.avi ...
    train/Fight/... train/NonFight/... val/Fight/... val/NonFight/...

Folder names are matched loosely: fight / violence / violent / assault mean
violent; nonfight / non_violence / normal / safe mean not violent.

Every video is turned into clips exactly like the live camera sees them:
16 frames spread over about 5 seconds, resized to 224x224. A long video gives
several clips (at most MAX_CLIPS_PER_VIDEO). Each clip is stored as one JPEG
strip (16 frames stacked vertically), so a few thousand clips stay small.
All clips of one video go to the same split, so the test score is honest.
"""
import json
import os
import random
import re
import shutil
import time
from collections import Counter

import cv2
import numpy as np

from python_engine.training.dataset import DatasetError, _safe_extract, _walk, SPLIT_WORDS

VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
CLIP_FRAMES = 16
CLIP_SECONDS = 4.8          # 16 samples, 0.3 s apart (config.VIOLENCE_MODEL_SAMPLE_INTERVAL)
FRAME_SIZE = 224
MAX_CLIPS_PER_VIDEO = 8
CLASSES = ("non_violent", "violent")   # index 1 is "violent", like the X3D head
VIOLENT = re.compile(r"^(fight|fights|fighting|violence|violent|assault|abuse|v)$")
NON_VIOLENT = re.compile(r"^(non.?fight|no.?fight|non.?violence|non.?violent|nonviolence|normal|safe|nv|"
                         r"no.?violence|peaceful)$")


def _class_of(path, folder):
    parts = os.path.relpath(path, folder).replace("\\", "/").lower().split("/")[:-1]
    for part in reversed(parts):
        if NON_VIOLENT.match(part):
            return 0
        if VIOLENT.match(part):
            return 1
    return None


def _split_of(path, folder):
    for part in os.path.relpath(path, folder).replace("\\", "/").lower().split("/")[:-1]:
        if part in SPLIT_WORDS:
            return SPLIT_WORDS[part]
    return None


def video_clips(path, max_clips=MAX_CLIPS_PER_VIDEO):
    """Return a list of clips (each 16 x 224 x 224 x 3 BGR uint8) from a video, or [] if unreadable."""
    capture = cv2.VideoCapture(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 1 or fps > 240:
            fps = 30.0
        frames = []
        while True:  # decode once; clips are short (seconds to a few minutes)
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA))
            if len(frames) > fps * 600:  # 10 minutes is plenty
                break
    finally:
        capture.release()
    if len(frames) < CLIP_FRAMES:
        return []
    window = min(len(frames), max(CLIP_FRAMES, round(CLIP_SECONDS * fps)))
    starts = [0] if len(frames) == window else list(range(0, len(frames) - window + 1, max(1, window // 2)))
    if len(starts) > max_clips:
        starts = [starts[round(i * (len(starts) - 1) / (max_clips - 1))] for i in range(max_clips)]
    clips = []
    for start in starts:
        index = np.linspace(start, start + window - 1, CLIP_FRAMES).round().astype(int)
        clips.append(np.stack([frames[i] for i in index]))
    return clips


def save_clip(clip, path):
    ok, data = cv2.imencode(".jpg", clip.reshape(-1, FRAME_SIZE, 3), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError("Could not encode a clip.")
    with open(path, "wb") as handle:
        handle.write(data.tobytes())


def load_clip(path):
    strip = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if strip is None or strip.shape[0] != CLIP_FRAMES * FRAME_SIZE:
        raise ValueError(f"Bad clip file: {path}")
    return strip.reshape(CLIP_FRAMES, FRAME_SIZE, FRAME_SIZE, 3)


def import_video_dataset(zip_path, dest, name, max_bytes=20 << 30, max_files=50_000, seed=42):
    if os.path.exists(dest):
        raise DatasetError("The dataset folder already exists.")
    raw = dest + ".unpacking"
    shutil.rmtree(raw, ignore_errors=True)
    os.makedirs(raw)
    try:
        _safe_extract(zip_path, raw, max_bytes, max_files, keep=VIDEO_TYPES)
    except BaseException:
        shutil.rmtree(raw, ignore_errors=True)
        raise
    out = dest + ".building"
    try:
        videos = sorted(p for p in _walk(raw) if os.path.splitext(p)[1].lower() in VIDEO_TYPES)
        if not videos:
            raise DatasetError("The zip has no videos (.mp4, .avi, .mov, .mkv, .webm).")
        labelled = [(p, _class_of(p, raw), _split_of(p, raw)) for p in videos]
        unknown = [p for p, c, _ in labelled if c is None]
        labelled = [item for item in labelled if item[1] is not None]
        if not labelled:
            raise DatasetError("Put the videos in class folders, e.g. 'Fight' and 'NonFight' "
                               "(or 'violence' and 'non_violence').")
        if len({c for _, c, _ in labelled}) < 2:
            raise DatasetError("Both classes are needed: violent and non-violent videos.")

        given = {s for _, _, s in labelled if s}
        if "train" in given and "val" in given:
            split_note = "kept the split from the zip"
            assigned = [(p, c, s or "train") for p, c, s in labelled]
        else:
            split_note = "made a 70/20/10 split (per class)"
            assigned = []
            rng = random.Random(seed)
            for cls in (0, 1):
                group = [p for p, c, _ in labelled if c == cls]
                rng.shuffle(group)
                train_end = round(len(group) * 0.7)
                val_end = train_end + max(1, round(len(group) * 0.2))
                assigned += [(p, cls, "train" if i < train_end else "val" if i < val_end else "test")
                             for i, p in enumerate(group)]

        counts = {s: Counter() for s in ("train", "val", "test")}
        videos_per = {s: Counter() for s in ("train", "val", "test")}
        unreadable = 0
        index = []
        for number, (path, cls, split) in enumerate(assigned, 1):
            clips = video_clips(path)
            if not clips:
                unreadable += 1
                continue
            folder = os.path.join(out, split, CLASSES[cls])
            os.makedirs(folder, exist_ok=True)
            for part, clip in enumerate(clips):
                file = os.path.join(split, CLASSES[cls], f"{number:05d}_{part}.jpg")
                save_clip(clip, os.path.join(out, file))
                index.append({"file": file.replace("\\", "/"), "label": cls, "split": split, "video": number})
            counts[split][CLASSES[cls]] += len(clips)
            videos_per[split][CLASSES[cls]] += 1
        if not index:
            raise DatasetError("None of the videos could be read.")
        if not counts["val"]:
            raise DatasetError("The validation split is empty.")
        splits = {s: {"clips": dict(counts[s]), "videos": dict(videos_per[s])} for s in counts if counts[s]}
        total_videos = sum(sum(v.values()) for v in videos_per.values())
        warnings = []
        if unknown:
            warnings.append(f"{len(unknown)} videos were not in a recognised class folder and were skipped.")
        if unreadable:
            warnings.append(f"{unreadable} videos could not be read (or were shorter than 16 frames) and were skipped.")
        for cls in CLASSES:
            have = sum(videos_per[s][cls] for s in videos_per)
            if have < 50:
                warnings.append(f"Only {have} {cls.replace('_', '-')} videos. Aim for 100+ of each.")
        report = {
            "type": "violence", "name": name, "classes": list(CLASSES), "split": split_note,
            "videos": total_videos, "clips": len(index), "splits": splits, "warnings": warnings,
            "has_test_split": bool(counts["test"]), "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(os.path.join(out, "clips.json"), "w", encoding="utf-8") as handle:
            json.dump(index, handle)
        with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        os.replace(out, dest)
        return report
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(raw, ignore_errors=True)
