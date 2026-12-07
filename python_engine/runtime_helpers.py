"""Detection logging and shared numeric helpers."""

import os
import tempfile

import requests
import numpy as np
import config


def save_npy_atomic(path, array):
    """Write a .npy file so a crash or a stopped engine never leaves it half
    written: the data goes to a temporary file that then replaces the old one.
    """
    path = str(path)
    folder = os.path.dirname(path) or "."
    fd, temp = tempfile.mkstemp(prefix=".tmp-", suffix=".npy", dir=folder)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def post_detection(data):

    try:

        response = requests.post(config.NODE_DETECTION_URL, json=data, timeout=1.0)

        if response.status_code not in (200, 201):

            print(
                "[LOG ERROR] "
                f"Node returned "
                f"{response.status_code}: "
                f"{response.text[:200]}"
            )

    except Exception as e:

        print(f"[LOG ERROR] " f"{e}")


def post_unknown_merge(keep_id, drop_id):
    """Tell the dashboard that drop_id is the same person as keep_id, so it
    rewrites that person's log history. Retries briefly if it is busy."""
    import time

    url = f"{config.NODE_API_URL}/api/unknowns/merge"
    for attempt in range(5):
        try:
            response = requests.post(url, json={"keep": keep_id, "drop": drop_id}, timeout=3.0)
            if response.status_code in (200, 201):
                return True
            print(f"[MERGE LOG ERROR] Node returned {response.status_code}: {response.text[:200]}")
            return False
        except Exception as e:
            if attempt == 4:
                print(f"[MERGE LOG ERROR] {e}")
            time.sleep(2 * (attempt + 1))
    return False


def emb_valid(emb):

    return emb is not None and isinstance(emb, np.ndarray) and emb.size > 0


def iou(a, b):

    ax1, ay1, ax2, ay2 = a

    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)

    iy1 = max(ay1, by1)

    ix2 = min(ax2, bx2)

    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    if inter == 0:

        return 0.0

    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter

    return inter / max(union, 1)
