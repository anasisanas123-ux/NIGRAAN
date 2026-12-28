"""Records ordinary footage from the live cameras, on request, for the Training tab.

One picture a second is saved while nothing special is happening. Training uses
the first part of each recording as "nothing here" examples; the last part is
never trained on and is used to count how often a new detector would have raised
a false alert. Pictures stay on this PC under data/normal_footage/ (ignored by git).
"""
import json
import os
import re
import shutil
import threading
import time

import cv2

SAFE_SESSION = re.compile(r"^nf-[0-9]{14}-[A-Za-z0-9_-]{1,40}$")


class NormalFootage:
    INTERVAL = 1.0
    MAX_MINUTES = 60
    MAX_PICTURES = 14400     # four hours in total, about 1.5 GB
    MIN_FREE_BYTES = 2 << 30
    MAX_WIDTH = 1280

    def __init__(self, folder, get_frame):
        self.folder, self.get_frame = folder, get_frame  # get_frame(camera) -> BGR picture or None
        self._lock = threading.RLock()
        self._running = {}  # camera -> {"session", "until", "started", "pictures", "stop"}

    def _sessions(self):
        try:
            names = sorted(n for n in os.listdir(self.folder) if SAFE_SESSION.match(n))
        except OSError:
            return []
        return [(n, sum(f.endswith(".jpg") for f in os.listdir(os.path.join(self.folder, n)))) for n in names]

    def start(self, camera, minutes):
        try:
            minutes = float(minutes)
        except (TypeError, ValueError):
            raise ValueError("Minutes must be a number.") from None
        if not 1 <= minutes <= self.MAX_MINUTES:
            raise ValueError(f"Choose between 1 and {self.MAX_MINUTES} minutes.")
        with self._lock:
            if camera in self._running:
                raise ValueError("This camera is already recording normal footage.")
            if self.get_frame(camera) is None:
                raise ValueError("The camera is offline.")
            if sum(count for _, count in self._sessions()) >= self.MAX_PICTURES:
                raise ValueError("Enough normal footage is stored. Delete the old footage first.")
            session = f"nf-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}-{camera}"
            os.makedirs(os.path.join(self.folder, session), exist_ok=True)
            job = {"session": session, "started": time.monotonic(), "seconds": minutes * 60, "pictures": 0,
                   "stop": threading.Event()}
            self._running[camera] = job
        threading.Thread(target=self._record, args=(camera, job), name="normal-footage", daemon=True).start()

    def _record(self, camera, job):
        folder = os.path.join(self.folder, job["session"])
        room = self.MAX_PICTURES - sum(count for _, count in self._sessions())
        try:
            while time.monotonic() - job["started"] < job["seconds"] and job["pictures"] < room:
                frame = self.get_frame(camera)
                if frame is not None:
                    if shutil.disk_usage(self.folder).free < self.MIN_FREE_BYTES:
                        print("[NORMAL FOOTAGE] stopped: the disk is almost full")
                        break
                    scale = min(1.0, self.MAX_WIDTH / frame.shape[1])
                    if scale < 1:
                        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        with open(os.path.join(folder, f"{job['pictures']:06d}.jpg"), "wb") as handle:
                            handle.write(data.tobytes())
                        job["pictures"] += 1
                if job["stop"].wait(self.INTERVAL):
                    break
        except OSError as error:
            print(f"[NORMAL FOOTAGE] {camera}: {error}")
        finally:
            with self._lock:
                self._running.pop(camera, None)
            if not job["pictures"]:
                shutil.rmtree(folder, ignore_errors=True)

    def stop(self, camera):
        with self._lock:
            job = self._running.get(camera)
        if job:
            job["stop"].set()

    def status(self):
        with self._lock:
            running = {camera: {"pictures": job["pictures"], "seconds": round(job["seconds"]),
                                "elapsed": round(time.monotonic() - job["started"])}
                       for camera, job in self._running.items()}
            pictures = sum(count for _, count in self._sessions())
        return {"recording": running, "pictures": pictures, "minutes": round(pictures * self.INTERVAL / 60, 1)}

    def clear(self):
        with self._lock:
            if self._running:
                raise ValueError("Stop the recording first.")
            for name, _count in self._sessions():
                shutil.rmtree(os.path.join(self.folder, name), ignore_errors=True)
