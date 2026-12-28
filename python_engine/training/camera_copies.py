"""Extra training pictures that look like security cameras, made from the user's own pictures.

A detector trained only on clear colour photos missed obvious fires on
black-and-white night cameras. For a share of the training pictures this writes
a grey, smaller, noisier, more compressed copy with the same labels. The
original dataset is never changed: copies go into the job's own folder.
"""
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SHARE = 0.30          # copies per original training picture
MAX_COPIES = 6000


def label_path(image_path):
    folder, name = os.path.split(image_path)
    parts = folder.replace("\\", "/").split("/")
    for i in range(len(parts) - 1, -1, -1):  # the last "images" folder, as Ultralytics does
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return "/".join(parts) + "/" + os.path.splitext(name)[0] + ".txt"


def camera_look(image, rng, seed):
    """A black-and-white security-camera version of a BGR picture (same shape of scene)."""
    # Infrared cameras show a flame or lamp as white: mostly use the brightest channel.
    grey = image.max(axis=2) if rng.random() < 0.5 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grey = np.clip((grey.astype(np.float32) - rng.uniform(0, 30)) * rng.uniform(0.85, 1.3), 0, 255)
    scale = rng.choice((320, 480, 640)) / max(grey.shape)
    if scale < 1:
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    grey += np.random.default_rng(seed).normal(0, rng.uniform(0, 6), grey.shape)
    return cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def add_camera_copies(train_dirs, out_dir, share=SHARE, limit=MAX_COPIES, seed=0):
    """Write the copies under out_dir/images and out_dir/labels; return how many were made."""
    images = sorted(os.path.join(folder, name).replace("\\", "/") for folder in train_dirs if os.path.isdir(folder)
                    for name in os.listdir(folder) if name.lower().endswith(IMAGE_TYPES))
    random.Random(seed).shuffle(images)
    chosen = images[:min(limit, int(len(images) * share))]
    for kind in ("images", "labels"):
        os.makedirs(os.path.join(out_dir, kind), exist_ok=True)

    def one(item):
        index, path = item
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return 0
        rng = random.Random(seed * 1_000_003 + index)
        ok, data = cv2.imencode(".jpg", camera_look(image, rng, seed + index),
                                [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 88)])
        if not ok:
            return 0
        name = f"camera_{index}"
        data.tofile(os.path.join(out_dir, "images", name + ".jpg"))
        labels = label_path(path)
        if os.path.isfile(labels):
            shutil.copyfile(labels, os.path.join(out_dir, "labels", name + ".txt"))
        return 1

    with ThreadPoolExecutor(4) as pool:
        return sum(pool.map(one, enumerate(chosen)))
