"""Restricted areas: log anyone inside a closed area. No recognition.

Each restricted zone (drawn in the dashboard's zone editor) is either
  "closed"  always restricted, or
  "hours"   open on some days between two times, restricted otherwise.
While a zone is restricted, this monitor runs its own person detector on the
raw camera frames (independent of face recognition and of the recognition
zone) and raises a "restricted_area_entry" alert when anyone is inside.
Each visit is logged with entry/exit time, duration, number of people and a
snapshot in data/restricted_log/<date>.jsonl.
"""
from collections import deque
from datetime import datetime, timezone
import json
import os
import re
import threading
import time
import uuid

import cv2

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _hhmm(value):
    hours, minutes = (int(v) for v in str(value).split(":"))
    return hours * 60 + minutes


def zone_is_restricted(zone, moment=None):
    """True when people must not be in this zone at this local time."""
    if zone.get("access", "closed") != "hours":
        return True
    moment = moment or datetime.now()
    # Stored days use JavaScript numbering: 0 = Sunday ... 6 = Saturday.
    js_day = (moment.weekday() + 1) % 7
    if js_day not in (zone.get("open_days") or []):
        return True
    now = moment.hour * 60 + moment.minute
    start, end = _hhmm(zone.get("open_from", "00:00")), _hhmm(zone.get("open_to", "23:59"))
    is_open = start <= now < end if start <= end else (now >= start or now < end)  # overnight hours
    return not is_open


def describe_access(zone):
    if zone.get("access", "closed") != "hours":
        return "always closed"
    days = [d for d in (zone.get("open_days") or []) if 0 <= d <= 6]
    names = ", ".join(DAY_NAMES[(d - 1) % 7] for d in sorted(days, key=lambda d: (d - 1) % 7))
    return f"open {names or 'never'} {zone.get('open_from', '00:00')}-{zone.get('open_to', '23:59')}"


def overlap_fraction(person, zone):
    """Share of the person's box that lies inside the zone (both normalised xyxy)."""
    ix1, iy1 = max(person[0], zone[0]), max(person[1], zone[1])
    ix2, iy2 = min(person[2], zone[2]), min(person[3], zone[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-9, (person[2] - person[0]) * (person[3] - person[1]))
    return inter / area


class RestrictedAreaMonitor:
    def __init__(self, config, zone_store, interval=0.5, min_overlap=0.3, exit_grace=3.0,
                 repeat_seconds=300.0):
        self.config = config
        self.zone_store = zone_store
        self.folder = os.path.join(config.DATA_DIR, "restricted_log")
        self.interval = float(getattr(config, "RESTRICTED_SAMPLE_INTERVAL", interval))
        self.min_overlap = float(getattr(config, "RESTRICTED_MIN_OVERLAP", min_overlap))
        self.exit_grace = float(exit_grace)
        self.repeat_seconds = float(getattr(config, "RESTRICTED_REPEAT_SECONDS", repeat_seconds))
        self._cond = threading.Condition()
        self._pending = {}
        self._last_sample = {}
        self._visits = {}          # (camera, zone_id) -> open visit dict
        self._vlock = threading.RLock()  # visits are touched by the frame and detector threads
        self._overlay = {}         # camera -> (monotonic, [(box, inside)], {zone_id: count})
        self._alerts = deque(maxlen=200)
        self._worker = None
        self._model = None
        self._state = "idle"
        self._error = None

    # ---------- zones ----------
    def _zones(self, camera_id):
        try:
            return self.zone_store.get(camera_id).get("restricted", [])
        except Exception:
            return []

    def closed_zones(self, camera_id, moment=None):
        return [z for z in self._zones(camera_id) if zone_is_restricted(z, moment)]

    # ---------- input (activity model interface) ----------
    def update(self, camera_id, frame):
        camera_id = str(camera_id)
        if frame is None:
            return
        closed = self.closed_zones(camera_id)
        if not closed:
            self._close_all(camera_id)
            return
        now = time.monotonic()
        with self._cond:
            if now - self._last_sample.get(camera_id, -1e9) < self.interval:
                return
            self._last_sample[camera_id] = now
            self._pending[camera_id] = (frame.copy(), now, closed)
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="restricted-areas", daemon=True)
                self._worker.start()
            self._cond.notify()

    def _run(self):
        try:
            with self._cond:
                self._state = "loading"
            from ultralytics import YOLO
            import torch
            self._device = 0 if torch.cuda.is_available() else "cpu"
            path = os.path.join(self.config.DATA_DIR, "models", "yolov8s.pt")
            if not os.path.isfile(path):
                from ultralytics.utils.downloads import attempt_download_asset
                os.makedirs(os.path.dirname(path), exist_ok=True)
                path = str(attempt_download_asset(path))
            self._model = YOLO(path)
            with self._cond:
                self._state = "ready"
        except Exception as error:
            with self._cond:
                self._state, self._error = "load_error", f"{type(error).__name__}: {error}"
            print(f"[RESTRICTED] model load failed: {self._error}")
            return
        while True:
            with self._cond:
                self._cond.wait_for(lambda: bool(self._pending))
                camera_id = next(iter(self._pending))
                frame, captured, closed = self._pending.pop(camera_id)
            try:
                height, width = frame.shape[:2]
                # Look only at the closed areas plus a margin, so distant people
                # in a large CCTV frame are still big enough to detect at 640 px.
                cx1, cy1, cx2, cy2 = self.crop_box(closed)
                px1, py1 = int(cx1 * width), int(cy1 * height)
                px2, py2 = max(px1 + 2, int(cx2 * width)), max(py1 + 2, int(cy2 * height))
                result = self._model.predict(frame[py1:py2, px1:px2], classes=[0], conf=0.40, imgsz=640,
                                             device=self._device, verbose=False)[0]
                boxes = []
                if result.boxes is not None and len(result.boxes):
                    for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy():
                        boxes.append([(x1 + px1) / width, (y1 + py1) / height,
                                      (x2 + px1) / width, (y2 + py1) / height])
                self.evaluate(camera_id, frame, boxes, closed, captured)
                with self._cond:
                    self._state, self._error = "ready", None
            except Exception as error:
                with self._cond:
                    self._state, self._error = "inference_error", f"{type(error).__name__}: {error}"
                print(f"[RESTRICTED] {camera_id}: {self._error}")

    @staticmethod
    def crop_box(zones, margin=0.5):
        """Normalised region covering all zones, grown by `margin` of its size on each side."""
        x1 = min(z["box"][0] for z in zones)
        y1 = min(z["box"][1] for z in zones)
        x2 = max(z["box"][2] for z in zones)
        y2 = max(z["box"][3] for z in zones)
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin
        return max(0.0, x1 - mx), max(0.0, y1 - my), min(1.0, x2 + mx), min(1.0, y2 + my)

    # ---------- rules ----------
    def evaluate(self, camera_id, frame, boxes, closed_zones, now):
        """boxes: normalised person boxes in one frame. Separate from detection for testing."""
        counts, inside_any = {}, [False] * len(boxes)
        for zone in closed_zones:
            zone_box = zone["box"]
            inside = [i for i, box in enumerate(boxes) if overlap_fraction(box, zone_box) >= self.min_overlap]
            for i in inside:
                inside_any[i] = True
            counts[zone["id"]] = len(inside)
            self._update_zone(camera_id, zone, len(inside), frame, [boxes[i] for i in inside], now)
        # Zones that opened (or were deleted) end their visit.
        open_ids = {z["id"] for z in closed_zones}
        with self._vlock:
            ended = [k for k in self._visits if k[0] == camera_id and k[1] not in open_ids]
        for key in ended:
            self._finish(key, time.time())
        with self._cond:
            self._overlay[camera_id] = (time.monotonic(), list(zip(boxes, inside_any)), counts)

    def _update_zone(self, camera_id, zone, count, frame, boxes, now):
        with self._vlock:
            self._update_zone_locked(camera_id, zone, count, frame, boxes, now)

    def _update_zone_locked(self, camera_id, zone, count, frame, boxes, now):
        key = (camera_id, zone["id"])
        visit = self._visits.get(key)
        if count:
            if visit is None:
                # Require a second frame so one false detection does not log a visit.
                visit = self._visits[key] = {"pending_since": now, "confirmed": False, "max_people": count,
                                             "last_present": now, "seen_frames": 1}
                return
            visit["last_present"] = now
            visit["seen_frames"] += 1
            visit["max_people"] = max(visit["max_people"], count)
            grace = max(0.0, float(zone.get("dwell_seconds", 0) or 0))
            if not visit["confirmed"] and visit["seen_frames"] >= 2 and now - visit["pending_since"] >= grace:
                visit.update(confirmed=True, last_alert=now, id=uuid.uuid4().hex[:12],
                             entered_at=time.time(), camera_id=camera_id, zone_id=zone["id"],
                             zone_name=zone["name"], access=describe_access(zone))
                visit["snapshot"] = self._snapshot(visit["id"], frame, zone["box"], boxes)
                self._alert(visit, count, first=True)
                self._log(visit)
            elif visit["confirmed"] and now - visit["last_alert"] >= self.repeat_seconds:
                visit["last_alert"] = now
                self._alert(visit, count, first=False)
        elif visit is not None and now - visit["last_present"] > self.exit_grace:
            self._finish(key, time.time())

    def _finish(self, key, wall_time):
        with self._vlock:
            visit = self._visits.pop(key, None)
        if visit and visit.get("confirmed"):
            visit["left_at"] = wall_time
            self._log(visit)

    def _close_all(self, camera_id):
        with self._vlock:
            keys = [k for k in self._visits if k[0] == camera_id]
        for key in keys:
            self._finish(key, time.time())
        with self._cond:
            self._overlay.pop(camera_id, None)

    # ---------- output ----------
    def _alert(self, visit, count, first):
        people = f"{count} person" if count == 1 else f"{count} people"
        text = (f"{people} in {visit['zone_name']} while it is restricted ({visit['access']})."
                if first else
                f"{people} still in {visit['zone_name']} ({int((time.time() - visit['entered_at']) / 60)} min).")
        with self._cond:
            self._alerts.append({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "camera_id": visit["camera_id"], "event_type": "restricted_area_entry",
                "zone_id": visit["zone_id"], "zone_name": visit["zone_name"], "people": count,
                "visit_id": visit["id"], "review_only": True, "description": text,
            })

    def _snapshot(self, visit_id, frame, zone_box, boxes):
        try:
            folder = os.path.join(self.folder, "snapshots")
            os.makedirs(folder, exist_ok=True)
            image = frame.copy()
            h, w = image.shape[:2]
            zx1, zy1, zx2, zy2 = zone_box
            cv2.rectangle(image, (int(zx1 * w), int(zy1 * h)), (int(zx2 * w), int(zy2 * h)), (0, 165, 255), 3)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(image, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 0, 255), 3)
            scale = min(1.0, 960 / w)
            if scale < 1:
                image = cv2.resize(image, (int(w * scale), int(h * scale)))
            cv2.imwrite(os.path.join(folder, f"{visit_id}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return f"snapshots/{visit_id}.jpg"
        except Exception:
            return None

    def _log(self, visit):
        """Append the visit to today's log; an exit rewrites the same visit id."""
        entered = datetime.fromtimestamp(visit["entered_at"])
        record = {
            "id": visit["id"], "camera_id": visit["camera_id"], "zone_id": visit["zone_id"],
            "zone_name": visit["zone_name"], "access": visit["access"],
            "entered_at": datetime.fromtimestamp(visit["entered_at"], timezone.utc).isoformat(),
            "left_at": (datetime.fromtimestamp(visit["left_at"], timezone.utc).isoformat()
                        if visit.get("left_at") else None),
            "duration_seconds": (round(visit["left_at"] - visit["entered_at"]) if visit.get("left_at") else None),
            "max_people": visit["max_people"], "snapshot": visit.get("snapshot"),
        }
        try:
            os.makedirs(self.folder, exist_ok=True)
            with open(os.path.join(self.folder, f"{entered:%Y-%m-%d}.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError as error:
            print(f"[RESTRICTED] could not write log: {error}")

    def log(self, date):
        """Visits on one local date (YYYY-MM-DD), newest first; ongoing visits included."""
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(date)):
            raise ValueError("Use a date like 2026-11-15.")
        visits = {}
        try:
            with open(os.path.join(self.folder, f"{date}.jsonl"), "r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    visits[record["id"]] = record  # the exit line replaces the entry line
        except OSError:
            pass
        return sorted(visits.values(), key=lambda r: r["entered_at"], reverse=True)

    def annotate(self, camera_id, frame):
        zones = self._zones(camera_id)
        if not zones:
            return frame
        with self._cond:
            seen = self._overlay.get(str(camera_id))
        fresh = seen and time.monotonic() - seen[0] < 2.0
        counts = seen[2] if fresh else {}
        frame = frame.copy()
        h, w = frame.shape[:2]
        for zone in zones:
            restricted = zone_is_restricted(zone)
            occupied = counts.get(zone["id"], 0) > 0
            colour = (0, 0, 255) if occupied else (0, 165, 255) if restricted else (0, 200, 0)
            x1, y1, x2, y2 = zone["box"]
            cv2.rectangle(frame, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), colour, 2)
            state = f"{counts[zone['id']]} INSIDE" if occupied else "closed" if restricted else "open"
            cv2.putText(frame, f"{zone['name'][:28]} - {state}", (int(x1 * w) + 3, max(14, int(y1 * h) + 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        if fresh:
            for (bx1, by1, bx2, by2), inside in seen[1]:
                if inside:
                    cv2.rectangle(frame, (int(bx1 * w), int(by1 * h)), (int(bx2 * w), int(by2 * h)), (0, 0, 255), 2)
        return frame

    def snapshot(self):
        with self._cond:
            return list(self._alerts)[::-1]

    def status(self):
        cameras = {}
        for camera_id in getattr(self.config, "CAMERA_SOURCES", {}):
            zones = self._zones(camera_id)
            if not zones:
                continue
            with self._cond:
                seen = self._overlay.get(camera_id)
            counts = seen[2] if seen and time.monotonic() - seen[0] < 2.0 else {}
            cameras[camera_id] = [{"id": z["id"], "name": z["name"], "access": describe_access(z),
                                   "restricted_now": zone_is_restricted(z), "people_inside": counts.get(z["id"], 0)}
                                  for z in zones]
        with self._cond:
            return {"state": self._state, "error": self._error, "cameras": cameras}
