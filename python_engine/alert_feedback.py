"""Learning from wrong alerts: saved alert pictures, "wrong alert" marks, ignored
spots and the Low / Normal / High sensitivity of each detector.

Everything stays on this PC under data/alert_feedback/ (ignored by git):
    settings.json          sensitivities and ignored spots
    alerts/<id>.json       what was reported, where, and whether it was wrong
    alerts/<id>.jpg        the camera picture, without drawings
    alerts/<id>.clip       violence only: the 16-frame clip the model judged
Unmarked alerts are only kept until newer ones replace them. Alerts marked wrong
are kept, because the Training tab uses them as "nothing here" examples.
"""
import json
import os
import re
import secrets
import threading
import time

import cv2
import numpy as np

LEVELS = ("low", "normal", "high")
SAFE_ID = re.compile(r"^al-[0-9]{14}-[0-9a-f]{6}$")
CLIP_SIZE = 224  # the same strip format as the training clips


def new_alert_id():
    return f"al-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}-{secrets.token_hex(3)}"


def overlap(a, b):
    """Shared area of two (x1, y1, x2, y2) boxes, 0 (none) to 1 (the same box)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


class AlertFeedback:
    KEEP_UNMARKED = 300
    KEEP_WRONG = 2000
    MAX_WIDTH = 1280
    # The same fixed object gives nearly the same box every time. A person who
    # walks past the spot holding something gives a clearly different one.
    SAME_SPOT = 0.5

    def __init__(self, folder):
        self.folder = folder
        self.alerts_dir = os.path.join(folder, "alerts")
        self.settings_path = os.path.join(folder, "settings.json")
        self._lock = threading.RLock()
        saved = self._read(self.settings_path) or {}
        levels = saved.get("sensitivity")
        self._levels = {str(k): v for k, v in levels.items() if v in LEVELS} if isinstance(levels, dict) else {}
        spots = saved.get("spots")
        self._spots = [s for s in spots if isinstance(s, dict) and len(s.get("box") or ()) == 4
                       and s.get("id")] if isinstance(spots, list) else []
        self._alerts = {}  # id -> details, oldest first
        try:
            names = sorted(os.listdir(self.alerts_dir))
        except OSError:
            names = []
        for name in names:
            alert_id = name[:-5]
            if name.endswith(".json") and SAFE_ID.match(alert_id):
                details = self._read(os.path.join(self.alerts_dir, name))
                if isinstance(details, dict):
                    self._alerts[alert_id] = details

    @staticmethod
    def _read(path):
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return None

    @staticmethod
    def _write(path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temp = f"{path}.tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        os.replace(temp, path)

    def _save_settings(self):
        self._write(self.settings_path, {"sensitivity": self._levels, "spots": self._spots})

    # ------------------------------------------------------------ sensitivity
    def sensitivity(self, detector):
        with self._lock:
            return self._levels.get(detector, "normal")

    def set_sensitivity(self, detector, level):
        if level not in LEVELS:
            raise ValueError("Sensitivity must be low, normal or high.")
        with self._lock:
            previous = dict(self._levels)
            self._levels[detector] = level
            try:
                self._save_settings()
            except OSError:
                self._levels = previous
                raise

    # ------------------------------------------------------------ ignored spots
    def ignored(self, camera_id, detector, label, box):
        with self._lock:
            return any(s["camera_id"] == camera_id and s["detector"] == detector and s["label"] == label
                       and overlap(s["box"], box) >= self.SAME_SPOT for s in self._spots)

    def spots(self):
        with self._lock:
            return [dict(s) for s in self._spots]

    def remove_spot(self, spot_id):
        with self._lock:
            kept = [s for s in self._spots if s["id"] != spot_id]
            if len(kept) == len(self._spots):
                raise KeyError(spot_id)
            previous, self._spots = self._spots, kept
            try:
                self._save_settings()
            except OSError:
                self._spots = previous
                raise

    # ------------------------------------------------------------ alerts
    def save(self, alert, detector, frame, label=None, box=None, clip=None):
        """Keep the picture behind an alert. Never raises: an alert matters more than its picture."""
        try:
            alert_id = alert["id"]
            os.makedirs(self.alerts_dir, exist_ok=True)
            height, width = frame.shape[:2]
            scale = min(1.0, self.MAX_WIDTH / width)
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            self._jpeg(frame, f"{alert_id}.jpg", 88)
            if clip:
                small = [cv2.resize(f, (CLIP_SIZE, CLIP_SIZE), interpolation=cv2.INTER_AREA) for f in clip]
                self._jpeg(np.concatenate(small), f"{alert_id}.clip", 92)
            details = {"id": alert_id, "detector": detector, "label": label, "wrong": False,
                       "box": [round(float(v), 4) for v in box] if box is not None else None,
                       "has_clip": bool(clip), "timestamp": alert.get("timestamp"),
                       "camera_id": str(alert.get("camera_id")), "event_type": alert.get("event_type"),
                       "description": alert.get("description"), "score": alert.get("score")}
            with self._lock:
                self._write(os.path.join(self.alerts_dir, f"{alert_id}.json"), details)
                self._alerts[alert_id] = details
                self._trim()
            return True
        except Exception as error:
            print(f"[ALERT PICTURE] not saved: {type(error).__name__}: {error}")
            return False

    def _jpeg(self, image, name, quality):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError("could not encode the picture")
        with open(os.path.join(self.alerts_dir, name), "wb") as handle:
            handle.write(data.tobytes())

    def _remove(self, alert_id):
        self._alerts.pop(alert_id, None)
        for ext in (".json", ".jpg", ".clip"):
            try:
                os.remove(os.path.join(self.alerts_dir, alert_id + ext))
            except OSError:
                pass

    def _trim(self):
        for wrong, keep in ((False, self.KEEP_UNMARKED), (True, self.KEEP_WRONG)):
            ids = [i for i, a in self._alerts.items() if bool(a.get("wrong")) == wrong]
            for alert_id in ids[:max(0, len(ids) - keep)]:
                self._remove(alert_id)

    def mark(self, alert_id, wrong=True, ignore_spot=False):
        """Say that an alert was wrong (or undo it). ignore_spot also silences that place on that camera."""
        if not isinstance(wrong, bool) or not isinstance(ignore_spot, bool):
            raise ValueError("wrong and ignore_spot must be true or false.")
        with self._lock:
            details = self._alerts.get(alert_id)
            if not details:
                raise KeyError(alert_id)
            if ignore_spot and not details.get("box"):
                raise ValueError("This alert is about the whole picture, so it has no spot to ignore.")
            updated = {**details, "wrong": wrong}
            self._write(os.path.join(self.alerts_dir, f"{alert_id}.json"), updated)
            self._alerts[alert_id] = updated
            place = (details["camera_id"], details["detector"], details["label"])
            if wrong and ignore_spot and not self.ignored(*place, details["box"]):
                self._spots.append({"id": alert_id, "camera_id": place[0], "detector": place[1], "label": place[2],
                                    "box": details["box"], "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                self._save_settings()
            elif not wrong and any(s["id"] == alert_id for s in self._spots):
                self.remove_spot(alert_id)
            return dict(updated)

    def describe(self, alert_id):
        """What the dashboard needs to show about one alert, or None when no picture was kept."""
        with self._lock:
            details = self._alerts.get(alert_id)
            return {"picture": True, "wrong": bool(details.get("wrong")), "box": details.get("box"),
                    "spot_ignored": any(s["id"] == alert_id for s in self._spots)} if details else None

    def picture(self, alert_id):
        path = os.path.join(self.alerts_dir, f"{alert_id}.jpg")
        return path if SAFE_ID.match(alert_id or "") and os.path.isfile(path) else None

    def summary(self):
        with self._lock:
            wrong = [a for a in self._alerts.values() if a.get("wrong")]
            return {"saved": len(self._alerts), "wrong": len(wrong), "spots": self.spots()}

    def clear(self):
        """Delete every saved alert picture. Sensitivities and ignored spots stay."""
        with self._lock:
            for alert_id in list(self._alerts):
                self._remove(alert_id)

    def forget_detector(self, detector):
        """A deleted detector takes its sensitivity and ignored spots with it."""
        with self._lock:
            if detector not in self._levels and not any(s["detector"] == detector for s in self._spots):
                return
            self._levels.pop(detector, None)
            self._spots = [s for s in self._spots if s["detector"] != detector]
            self._save_settings()
