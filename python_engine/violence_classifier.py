"""Optional RWF-2000 X3D-M violence cue model.

The classifier produces scene-level review cues only; it never assigns a
person identity or makes a finding about an individual.
"""

from collections import deque
import os
import queue
import threading
import time

import cv2
import numpy as np

from python_engine.alert_feedback import new_alert_id


def _numpy2_scalar(dtype, data):
    """Read NumPy 2 scalar metadata using the project's pinned NumPy 1.26."""
    from numpy.core.multiarray import scalar
    return scalar(dtype, data)


# PyTorch 2.4 keys its restricted allowlist by a callable's module and name.
# The checkpoint references the NumPy 2 path; do not change NumPy's own globals.
_numpy2_scalar.__module__ = 'numpy._core.multiarray'
_numpy2_scalar.__name__ = 'scalar'
_numpy2_scalar.__qualname__ = 'scalar'


class ViolenceClassifier:
    def __init__(
        self,
        checkpoint_path,
        enabled=True,
        threshold=0.55,
        confirm_windows=2,
        sample_interval=0.25,
        inference_interval=1.0,
        cooldown=20.0,
        confirm_window=3,
        strong_score=None,
        min_people=2,
        zoom_on_people=False,
    ):
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.enabled = bool(enabled)
        self.threshold = float(threshold)
        self.confirm_windows = max(1, int(confirm_windows))
        # A fight is bursty: alert on confirm_windows positives among the last
        # confirm_window clips (one calm clip no longer cancels it). strong_score
        # (off by default) would alert on a single clip; one sudden movement can
        # score high once, a fight keeps scoring high.
        self.confirm_window = max(self.confirm_windows, int(confirm_window))
        self.strong_score = float("inf") if strong_score is None else float(strong_score)
        self._base_threshold, self._shift = self.threshold, 0.0
        self._base_confirm = (self.confirm_windows, self.confirm_window)
        self.on_alert = None  # called with (alert, clip) after an alert
        # A fight needs two people. When the engine reports how many people it
        # sees on a camera, clips with fewer than this many never count.
        self.min_people = max(0, int(min_people))
        self._people = {}  # camera -> recent (time, people in view)
        # Also score a crop around the people, so a fight far from the camera is not tiny.
        self.zoom_on_people = bool(zoom_on_people)
        self._boxes = {}  # camera -> recent (time, boxes as 0-1 fractions of the picture)
        self.sample_interval = max(0.05, float(sample_interval))
        self.inference_interval = max(0.25, float(inference_interval))
        self.cooldown = max(1.0, float(cooldown))
        self._lock = threading.Lock()
        self._frames = {}
        self._last_sample = {}
        self._last_enqueue = {}
        self._streaks = {}  # camera -> recent positive/negative clip history
        self._last_alert = {}
        self._alerts = deque(maxlen=200)
        self._queue = queue.Queue(maxsize=2)
        self._worker_started = False
        # Before the first frame the model is not missing, just not started yet.
        self._state = ("disabled" if not self.enabled else
                       "waiting_frames" if os.path.isfile(self.checkpoint_path) else "weights_missing")
        self._error = None
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._camera_status = {}

    def status(self):
        with self._lock:
            cameras = {}
            for camera_id, frames in self._frames.items():
                cameras[camera_id] = {
                    **self._camera_status.get(camera_id, {}),
                    "sampled_frames": len(frames),
                    "required_frames": 16,
                }
            return {"state": self._state, "error": self._error,
                    "device": str(self._device), "cameras": cameras}

    def snapshot(self):
        with self._lock:
            return list(self._alerts)[::-1]

    PEOPLE_WINDOW = 6.0  # seconds: one clip (about 5 s) plus the engine's delay

    def set_people(self, cam_id, people, now=None):
        """The people the engine currently sees: their boxes (0-1 fractions), or only how many."""
        now = time.monotonic() if now is None else float(now)
        boxes = [] if isinstance(people, int) else [tuple(map(float, box)) for box in people]
        count = people if isinstance(people, int) else len(boxes)
        with self._lock:
            recent = self._boxes.setdefault(str(cam_id), deque())
            recent.append((now, boxes))
            while recent and now - recent[0][0] > self.PEOPLE_WINDOW:
                recent.popleft()
            seen = self._people.setdefault(str(cam_id), deque())
            seen.append((now, int(count)))
            while seen and now - seen[0][0] > self.PEOPLE_WINDOW:
                seen.popleft()

    @staticmethod
    def _people_region(boxes, width, height, margin=0.10):
        """Pixel crop around everyone, in the camera's own shape; None when it would not zoom in."""
        if not boxes or width < 1 or height < 1:
            return None
        x1, y1 = min(b[0] for b in boxes) * width, min(b[1] for b in boxes) * height
        x2, y2 = max(b[2] for b in boxes) * width, max(b[3] for b in boxes) * height
        if x2 <= x1 or y2 <= y1:
            return None
        # Keeping the camera's shape means people are not squeezed differently.
        scale = max((x2 - x1) / width, (y2 - y1) / height) * (1 + 2 * margin)
        if scale >= 0.95:
            return None
        crop_w, crop_h = width * scale, height * scale
        left = min(max(0.0, (x1 + x2 - crop_w) / 2), width - crop_w)
        top = min(max(0.0, (y1 + y2 - crop_h) / 2), height - crop_h)
        return int(left), int(top), max(int(left) + 1, int(left + crop_w)), max(int(top) + 1, int(top + crop_h))

    def _too_few_people(self, camera_id, now):
        """True when the engine recently saw somebody, but never min_people at once.

        Seeing nobody means the picture is too poor to tell (small, blurred
        CCTV): the violence score then decides alone.
        """
        counts = [count for seen_at, count in self._people.get(camera_id, ())
                  if now - seen_at <= self.PEOPLE_WINDOW]
        return bool(counts) and 0 < max(counts) < self.min_people

    # Low / Normal / High: added to the model's own alert score, and positive clips
    # needed among the last few (None: as configured).
    SENSITIVITY = {"low": (0.10, (3, 4)), "normal": (0.0, None), "high": (-0.20, None)}

    def set_sensitivity(self, level):
        with self._lock:
            shift, needed = self.SENSITIVITY[level]
            self._shift = shift
            self.threshold = min(0.95, max(0.05, self._base_threshold + shift))
            self.confirm_windows, self.confirm_window = needed or self._base_confirm
            self._streaks.clear()

    def switch_model(self, checkpoint_path, threshold):
        """Use another checkpoint (a retrained version, or the original) from the next clip on."""
        with self._lock:
            self.checkpoint_path = os.path.abspath(checkpoint_path)
            self._base_threshold = float(threshold)
            self.threshold = min(0.95, max(0.05, self._base_threshold + self._shift))
            self._reload = True
            self._streaks.clear()
            self._camera_status.clear()
            if self._state in ("load_error", "weights_missing"):
                self._state, self._error = "waiting_frames", None
                self._worker_started = False  # a failed worker has exited; start a new one
                self._reload = False            # the new worker loads the new path anyway

    def preload(self):
        """Load the model in the background now, so the status is accurate before any camera connects."""
        with self._lock:
            if self.enabled and not self._worker_started and os.path.isfile(self.checkpoint_path):
                self._worker_started = True
                self._state = "loading"
                threading.Thread(target=self._worker, name="violence-model", daemon=True).start()

    def update(self, cam_id, frame, now=None):
        """Sample raw BGR frames and enqueue a recent 16-frame scene clip."""
        if not self.enabled or frame is None:
            return
        if not os.path.isfile(self.checkpoint_path):
            with self._lock:
                if self._state != "load_error":
                    self._state = "weights_missing"
            return

        now = time.monotonic() if now is None else float(now)
        camera_id = str(cam_id)
        with self._lock:
            if self._state == "load_error":
                return
            if not self._worker_started:
                self._worker_started = True
                threading.Thread(target=self._worker, name="violence-model", daemon=True).start()
                self._state = "loading"
            if now - self._last_sample.get(camera_id, -float("inf")) < self.sample_interval:
                return
            if now - self._last_sample.get(camera_id, now) > max(2.0, self.sample_interval * 4):
                # Never classify a clip stitched together across a camera outage.
                self._frames.pop(camera_id, None)
                self._streaks.pop(camera_id, None)
                self._last_enqueue.pop(camera_id, None)
                self._camera_status.pop(camera_id, None)
            self._last_sample[camera_id] = now
            self._frames.setdefault(camera_id, deque(maxlen=16)).append(frame.copy())
            frames = self._frames[camera_id]
            if len(frames) < 16 or now - self._last_enqueue.get(camera_id, -float("inf")) < self.inference_interval:
                return
            self._last_enqueue[camera_id] = now
            clip = list(frames)
            clip_seconds = self.sample_interval * 16
            boxes = [box for seen_at, seen in self._boxes.get(camera_id, ())
                     if now - seen_at <= clip_seconds for box in seen] if self.zoom_on_people else []

        try:
            self._queue.put_nowait((camera_id, clip, boxes))
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((camera_id, clip, boxes))
            except queue.Full:
                pass

    def _load_model(self, device_override=None):
        import torch
        from torch import nn
        from pytorchvideo.models.hub import x3d_m

        model = x3d_m(pretrained=False)
        # NumPy 1.26 can expose an incomplete `_core` namespace. Import the
        # scalar constructor directly rather than treating that as NumPy 2.
        from numpy.core.multiarray import scalar as numpy_scalar
        from _codecs import encode as bytes_encode
        # Protocol-2 NumPy scalar metadata also reconstructs its raw bytes via
        # _codecs.encode, which PyTorch 2.4 does not include by default.
        safe_types = [numpy_scalar, _numpy2_scalar, np.dtype,
                      type(np.dtype(np.float64)), bytes_encode]
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        if safe_globals is not None:
            with safe_globals(safe_types):
                checkpoint = torch.load(
                    self.checkpoint_path,
                    map_location="cpu",
                    weights_only=True,
                )
        elif hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals(safe_types)
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        else:
            raise RuntimeError(
                "This checkpoint needs PyTorch 2.4 or newer for restricted safe loading. "
                "Update torch and torchvision from the matching PyTorch index."
            )
        state = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
        if not isinstance(state, dict):
            raise ValueError("Checkpoint does not contain a model state dictionary.")
        clean_state = {}
        for key, value in state.items():
            key = key.removeprefix("module.")
            key = key.removeprefix("backbone.")
            clean_state[key] = value
        # The selected final checkpoint was trained with dropout before its
        # binary projection, while baseline X3D checkpoints use a plain Linear.
        head_key = "blocks.5.proj.1.weight"
        if head_key in clean_state:
            dropout = float(checkpoint.get("hyper_params", {}).get("dropout", 0.3))
            model.blocks[5].proj = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(2048, 2),
            )
        else:
            model.blocks[5].proj = nn.Linear(2048, 2)
        model.load_state_dict(clean_state, strict=True)
        device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
        model.to(device).eval()
        return torch, model, device

    @staticmethod
    def _preprocess(frames, torch, device):
        clip = []
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            clip.append(rgb.astype(np.float32) / 255.0)
        array = np.stack(clip, axis=0)  # T,H,W,C
        tensor = torch.from_numpy(array).permute(3, 0, 1, 2).contiguous()
        mean = torch.tensor([0.45, 0.45, 0.45], dtype=tensor.dtype).view(3, 1, 1, 1)
        std = torch.tensor([0.225, 0.225, 0.225], dtype=tensor.dtype).view(3, 1, 1, 1)
        return ((tensor - mean) / std).unsqueeze(0).to(device)

    def _worker(self):
        try:
            torch, self._model, self._device = self._load_model()
            self._torch = torch
            with self._lock:
                self._state = "ready"
                self._error = None
        except Exception as error:
            with self._lock:
                self._state = "load_error"
                self._error = f"{type(error).__name__}: {error}"
            return

        while True:
            camera_id, frames, boxes = self._queue.get()
            if getattr(self, "_reload", False):
                with self._lock:
                    self._reload = False
                try:
                    _torch, self._model, self._device = self._load_model()
                    print(f"[VIOLENCE] switched to {os.path.basename(self.checkpoint_path)}")
                except Exception as error:
                    with self._lock:
                        self._state, self._error = "load_error", f"{type(error).__name__}: {error}"
                    self._queue.task_done()
                    return
            try:
                score = self._score_clip(frames, boxes)
                with self._lock:
                    self._state = "ready"
                    self._error = None
                alert = self._record_score(camera_id, score)
                if alert and self.on_alert is not None:
                    self.on_alert(alert, frames)
            except Exception as error:
                with self._lock:
                    self._state = "inference_error"
                    self._error = f"{type(error).__name__}: {error}"
                    self._streaks.pop(camera_id, None)
            finally:
                self._queue.task_done()

    def _score_clip(self, frames, boxes):
        """Violence score of the full picture, or of the crop around the people if that is higher."""
        height, width = frames[0].shape[:2]
        region = self._people_region(boxes, width, height)
        clips = [frames]
        if region is not None and all(frame.shape[:2] == (height, width) for frame in frames):
            x1, y1, x2, y2 = region
            clips.append([frame[y1:y2, x1:x2] for frame in frames])
        scores = []
        for clip in clips:
            inputs = self._preprocess(clip, self._torch, self._device)
            with self._torch.inference_mode():
                scores.append(self._violence_probability(self._model(inputs)))
        return max(scores)

    @staticmethod
    def _violence_probability(prediction):
        # PyTorchVideo's X3D head already applies Softmax. Applying it again
        # compresses the scores and makes the configured threshold misleading.
        values = prediction.detach().float().cpu().numpy()
        if (values.shape != (1, 2) or not np.isfinite(values).all()
                or np.any(values < 0) or np.any(values > 1)
                or not np.isclose(values.sum(), 1.0, atol=1e-4)):
            raise ValueError('Expected two finite X3D class probabilities summing to one.')
        return float(values[0, 1])

    def _record_score(self, camera_id, score):
        """Count one clip; returns the alert when it raises one."""
        now = time.monotonic()
        with self._lock:
            history = self._streaks.setdefault(camera_id, deque(maxlen=self.confirm_window))
            too_few = self._too_few_people(camera_id, now)
            history.append(score >= self.threshold and not too_few)
            positives = sum(history)
            self._camera_status[camera_id] = {
                "score": round(float(score), 4),
                "threshold": self.threshold,
                "too_few_people": too_few,
                "positive_windows": positives,
                "required_positive_windows": self.confirm_windows,
                "last_inference_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if too_few or score < self.threshold or (positives < self.confirm_windows and score < self.strong_score):
                return None
            if now - self._last_alert.get(camera_id, -float("inf")) < self.cooldown:
                return None
            self._last_alert[camera_id] = now
            alert = {
                "id": new_alert_id(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time())),
                "camera_id": camera_id,
                "event_type": "possible_violent_activity",
                "description": (
                    f"Video model raised a possible violence cue (score {score:.2f}). "
                    "Review the footage; this is not a confirmed event."
                ),
                "score": round(score, 4),
                "review_only": True,
                "model": "RWF-2000 X3D-M",
            }
            self._alerts.append(alert)
            return alert


def create_default_classifier(config):
    return ViolenceClassifier(
        checkpoint_path=getattr(
            config,
            "VIOLENCE_MODEL_PATH",
            os.path.join(config.DATA_DIR, "models", "violence_rwf2000_x3d_m.pt"),
        ),
        enabled=getattr(config, "VIOLENCE_MODEL_ENABLED", True),
        threshold=getattr(config, "VIOLENCE_MODEL_THRESHOLD", 0.55),
        confirm_windows=getattr(config, "VIOLENCE_MODEL_CONFIRM_WINDOWS", 2),
        sample_interval=getattr(config, "VIOLENCE_MODEL_SAMPLE_INTERVAL", 0.25),
        inference_interval=getattr(config, "VIOLENCE_MODEL_INFERENCE_INTERVAL", 1.0),
        cooldown=getattr(config, "VIOLENCE_MODEL_ALERT_COOLDOWN", 20.0),
        confirm_window=getattr(config, "VIOLENCE_MODEL_CONFIRM_WINDOW", 3),
        strong_score=getattr(config, "VIOLENCE_MODEL_STRONG_SCORE", None),
        min_people=getattr(config, "VIOLENCE_MODEL_MIN_PEOPLE", 2),
        zoom_on_people=getattr(config, "VIOLENCE_MODEL_ZOOM_ON_PEOPLE", True),
    )
