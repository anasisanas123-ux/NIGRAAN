"""Asynchronous, scene-level gun/knife review cues from a separate ONNX model."""
from collections import deque
import ast
import os
import threading
import time

import cv2
import numpy as np

from python_engine.alert_feedback import new_alert_id


class WeaponDetector:
    LABELS = ('gun', 'knife')

    # Weapons in a hand are small in a full 1080p frame shrunk to 640 px, so
    # each person seen by the engine is also checked as a zoomed-in crop.
    MAX_PERSON_CROPS = 4
    PERSON_BOX_TTL = 1.5          # seconds a person box from the engine stays usable
    CROP_MARGIN = (0.35, 0.15)    # widen the person box (arms out, item held to the side)
    MIN_CROP = 96                 # pixels; smaller people are covered by the full frame

    def __init__(self, model_path, enabled=True, thresholds=None, interval=.5,
                 confirm_frames=2, cooldown=20., result_ttl=2., use_gpu=True,
                 confirm_window=4, strong_score=None, sensitivities=None):
        self.model_path = os.path.abspath(model_path)
        self.enabled = bool(enabled)
        self.thresholds = dict(thresholds or {'gun': .55, 'knife': .60})
        # Alert levels behind the Low / Normal / High choice on the Live page.
        self.sensitivities = {**{k: dict(v) for k, v in (sensitivities or {}).items()}, 'normal': dict(self.thresholds)}
        self.on_alert = None  # called with (alert, frame, label, box) after an alert
        self.ignore = None    # (camera, label, box) -> True for a spot the operator silenced
        self.interval = max(.2, float(interval))
        self.confirm_frames = max(2, int(confirm_frames))
        # An alert needs confirm_frames hits among the last confirm_window checks,
        # in about the same place each time. False detections (a hand, a phone, a
        # headset) flicker from spot to spot; a held weapon does not. One blurred
        # or turned-away frame does not cancel a real weapon.
        self.confirm_window = max(self.confirm_frames, int(confirm_window))
        # Optional: a single hit this confident alerts at once. Off by default,
        # because one frame is not enough evidence for a weapon alert.
        self.strong_score = float('inf') if strong_score is None else float(strong_score)
        self.cooldown = max(1., float(cooldown))
        self.result_ttl = float(result_ttl)
        self.use_gpu = bool(use_gpu)
        self._condition = threading.Condition()
        self._pending = {}
        self._last_sample = {}
        self._cameras = {}
        self._people = {}
        self._streaks = {}  # (camera, label) -> boxes found in each recent check
        self._last_alert = {}
        self._alerts = deque(maxlen=200)
        self._started = False
        self._session = None
        self._device = 'not loaded'
        self._error = None
        self._state = ('disabled' if not enabled else
                       'waiting_frames' if os.path.isfile(self.model_path) else 'weights_missing')

    def set_sensitivity(self, level):
        with self._condition:
            self.thresholds = {**self.sensitivities['normal'], **self.sensitivities.get(level, {})}
            self._streaks.clear()

    def preload(self):
        """Load the model in the background now, so the status is accurate before any camera connects."""
        with self._condition:
            if self.enabled and not self._started and os.path.isfile(self.model_path):
                self._started = True
                self._state = 'loading'
                threading.Thread(target=self._worker, name='weapon-detector', daemon=True).start()

    def set_people(self, camera_id, boxes, now=None):
        """Normalised [x1, y1, x2, y2] boxes of the people the engine is tracking on a camera."""
        now = time.monotonic() if now is None else float(now)
        clean = []
        for box in boxes or ():
            try:
                x1, y1, x2, y2 = [min(1.0, max(0.0, float(v))) for v in box]
            except (TypeError, ValueError):
                continue
            if x2 > x1 and y2 > y1:
                clean.append((x1, y1, x2, y2))
        with self._condition:
            self._people[str(camera_id)] = (now, clean)

    def status(self):
        with self._condition:
            return {'state': self._state, 'error': self._error, 'device': self._device,
                    'classes': list(self.LABELS), 'thresholds': dict(self.thresholds),
                    'cameras': {cam: {key: value for key, value in info.items()
                                     if key != 'captured_at'} for cam, info in self._cameras.items()}}

    def snapshot(self):
        with self._condition:
            return list(self._alerts)[::-1]

    def update(self, camera_id, frame, now=None):
        if not self.enabled or frame is None:
            return
        now = time.monotonic() if now is None else float(now)
        camera_id = str(camera_id)
        with self._condition:
            if self._state == 'load_error':
                return
            if not os.path.isfile(self.model_path):
                self._state = 'weights_missing'
                return
            if now - self._last_sample.get(camera_id, -float('inf')) < self.interval:
                return
            if not self._started:
                self._started = True
                self._state = 'loading'
                threading.Thread(target=self._worker, name='weapon-detector', daemon=True).start()
            self._last_sample[camera_id] = now
            if camera_id not in self._pending and len(self._pending) >= 4:
                self._pending.pop(next(iter(self._pending)))
            seen_at, people = self._people.get(camera_id, (-float('inf'), []))
            people = list(people) if now - seen_at <= self.PERSON_BOX_TTL else []
            self._pending[camera_id] = (frame.copy(), now, people)
            self._condition.notify()

    def _load_session(self):
        # PyTorch must load its CUDA/cuDNN DLLs before ONNX Runtime does: if
        # ONNX Runtime goes first on Windows, later PyTorch GPU models (violence,
        # custom detectors) fail with "cudnn_cnn64_9.dll ... procedure not found".
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = ['CPUExecutionProvider']
        if self.use_gpu and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'CUDAExecutionProvider')
        session = ort.InferenceSession(self.model_path, sess_options=options, providers=providers)
        names = ast.literal_eval(session.get_modelmeta().custom_metadata_map.get('names', '{}'))
        if names != {0: 'gun', 1: 'knife'}:
            raise ValueError('Weapon model must contain exactly gun and knife classes.')
        if session.get_inputs()[0].shape != [1, 3, 640, 640]:
            raise ValueError('Weapon model must accept one 640x640 RGB image.')
        self._device = 'gpu' if session.get_providers()[0] == 'CUDAExecutionProvider' else 'cpu'
        return session

    def _person_crops(self, frame, people):
        """Pixel regions around the largest people, widened to include held objects."""
        height, width = frame.shape[:2]
        regions = []
        mx, my = self.CROP_MARGIN
        for x1, y1, x2, y2 in sorted(people, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
            bw, bh = x2 - x1, y2 - y1
            left = int(max(0.0, x1 - bw * mx) * width)
            right = int(min(1.0, x2 + bw * mx) * width)
            top = int(max(0.0, y1 - bh * my) * height)
            bottom = int(min(1.0, y2 + bh * my) * height)
            if right - left < self.MIN_CROP or bottom - top < self.MIN_CROP:
                continue
            # A crop that already fills most of the frame adds nothing over the full frame.
            if (right - left) * (bottom - top) > 0.6 * width * height:
                continue
            regions.append((left, top, right, bottom))
            if len(regions) >= self.MAX_PERSON_CROPS:
                break
        return regions

    @staticmethod
    def _merge(detections):
        """One box per object when the full frame and a person crop both found it."""
        merged = []
        for label in WeaponDetector.LABELS:
            items = [d for d in detections if d['weapon_type'] == label]
            if not items:
                continue
            boxes = [[d['box'][0], d['box'][1], d['box'][2] - d['box'][0], d['box'][3] - d['box'][1]] for d in items]
            keep = cv2.dnn.NMSBoxes(boxes, [d['confidence'] for d in items], 0., .45)
            merged.extend(items[int(i)] for i in np.asarray(keep).reshape(-1))
        return sorted(merged, key=lambda item: item['confidence'], reverse=True)[:10]

    def _infer(self, frame, people=()):
        detections = self._infer_image(frame)
        height, width = frame.shape[:2]
        for left, top, right, bottom in self._person_crops(frame, people):
            rw, rh = right - left, bottom - top
            for item in self._infer_image(frame[top:bottom, left:right]):
                x1, y1, x2, y2 = item['box']
                item['box'] = [(left + x1 * rw) / width, (top + y1 * rh) / height,
                               (left + x2 * rw) / width, (top + y2 * rh) / height]
                item['source'] = 'person crop'
                detections.append(item)
        return self._merge(detections)

    def _infer_image(self, frame):
        height, width = frame.shape[:2]
        ratio = min(640 / width, 640 / height)
        resized_width, resized_height = round(width * ratio), round(height * ratio)
        left, top = (640 - resized_width) // 2, (640 - resized_height) // 2
        image = np.full((640, 640, 3), 114, np.uint8)
        image[top:top + resized_height, left:left + resized_width] = cv2.resize(
            frame, (resized_width, resized_height))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        output = self._session.run(None, {self._session.get_inputs()[0].name: tensor})[0]
        return self._decode(output, width, height, ratio, left, top)

    def _decode(self, output, width, height, ratio, left, top):
        output = np.asarray(output)
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] != 6:
            raise ValueError('Unexpected gun/knife model output shape.')
        if not np.isfinite(output).all():
            raise ValueError('Weapon model returned non-finite predictions.')
        predictions = output[0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[:, 4:].max(axis=1)
        results = []
        for class_id, label in enumerate(self.LABELS):
            selected = predictions[(classes == class_id) & (scores >= self.thresholds[label]) & (scores <= 1.)]
            boxes, confidences = [], []
            for row in selected:
                cx, cy, bw, bh = row[:4]
                x1 = float(np.clip((cx - bw / 2 - left) / ratio, 0, width))
                y1 = float(np.clip((cy - bh / 2 - top) / ratio, 0, height))
                x2 = float(np.clip((cx + bw / 2 - left) / ratio, 0, width))
                y2 = float(np.clip((cy + bh / 2 - top) / ratio, 0, height))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                confidences.append(float(row[4 + class_id]))
            indices = cv2.dnn.NMSBoxes(boxes, confidences, 0., .45) if boxes else []
            for index in np.asarray(indices).reshape(-1):
                x, y, w, h = boxes[int(index)]
                results.append({'weapon_type': label, 'confidence': confidences[int(index)],
                                'box': [x / width, y / height, (x + w) / width, (y + h) / height]})
        return sorted(results, key=lambda item: item['confidence'], reverse=True)[:10]

    @staticmethod
    def _same_place(first, second):
        """True when two normalised boxes could be one held object about a second apart."""
        reach_x = max(.10, first[2] - first[0], second[2] - second[0])
        reach_y = max(.15, first[3] - first[1], second[3] - second[1])
        return (abs(first[0] + first[2] - second[0] - second[2]) / 2 <= reach_x
                and abs(first[1] + first[3] - second[1] - second[3]) / 2 <= reach_y)

    def _record_result(self, camera_id, detections, captured_at, now=None, frame=None):
        now = time.monotonic() if now is None else float(now)
        raised = []
        with self._condition:
            previous = self._cameras.get(camera_id, {})
            stale = now - captured_at > self.result_ttl
            gap = captured_at - previous.get('captured_at', captured_at) > self.result_ttl
            if stale:
                detections = []
            if self.ignore is not None:
                detections = [item for item in detections
                              if not self.ignore(camera_id, item['weapon_type'], item['box'])]
            confirmed = []  # only these are drawn on the video
            for label in self.LABELS:
                key = (camera_id, label)
                found = [item for item in detections if item['weapon_type'] == label]
                if gap:
                    self._streaks.pop(key, None)
                history = self._streaks.setdefault(key, deque(maxlen=self.confirm_window))
                history.append([item['box'] for item in found])
                found = [item for item in found if item['confidence'] >= self.strong_score
                         or sum(any(self._same_place(item['box'], box) for box in boxes)
                                for boxes in history) >= self.confirm_frames]
                if not found:
                    continue
                confirmed.extend(found)
                best = max(found, key=lambda item: item['confidence'])
                score = best['confidence']
                if now - self._last_alert.get(key, -float('inf')) < self.cooldown:
                    continue
                self._last_alert[key] = now
                alert = {
                    'id': new_alert_id(), 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'camera_id': camera_id, 'event_type': 'possible_weapon',
                    'weapon_type': label, 'score': round(score, 4), 'review_only': True,
                    'description': f'Possible {label} visible (score {score:.2f}). Review the camera footage.',
                }
                self._alerts.append(alert)
                raised.append((alert, label, best['box']))
            self._cameras[camera_id] = {
                'captured_at': captured_at, 'detections': confirmed,
                'unconfirmed': len(detections) - len(confirmed),
                'last_inference_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            }
            self._state, self._error = 'ready', None
        if self.on_alert is not None and frame is not None:
            for alert, label, box in raised:
                self.on_alert(alert, frame, label, box)

    def annotate(self, camera_id, frame, now=None):
        now = time.monotonic() if now is None else float(now)
        with self._condition:
            info = self._cameras.get(camera_id, {})
            detections = list(info.get('detections', [])) if now - info.get('captured_at', 0) <= self.result_ttl else []
        if not detections:
            return frame
        frame = frame.copy()
        height, width = frame.shape[:2]
        for item in detections:
            x1, y1, x2, y2 = [int(value * size) for value, size in zip(item['box'], (width, height, width, height))]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(frame, f"Possible {item['weapon_type']} {item['confidence']:.2f}",
                        (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 165, 255), 2)
        return frame

    def _worker(self):
        try:
            self._session = self._load_session()
        except Exception as error:
            with self._condition:
                self._state, self._error = 'load_error', f'{type(error).__name__}: {error}'
            return
        with self._condition:
            self._state, self._error = 'ready', None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: bool(self._pending))
                camera_id = next(iter(self._pending))
                frame, captured_at, people = self._pending.pop(camera_id)
            try:
                self._record_result(camera_id, self._infer(frame, people), captured_at, frame=frame)
            except Exception as error:
                with self._condition:
                    self._state, self._error = 'inference_error', f'{type(error).__name__}: {error}'
                    self._cameras.pop(camera_id, None)
                    for label in self.LABELS:
                        self._streaks.pop((camera_id, label), None)


def create_default_weapon_detector(config):
    return WeaponDetector(
        config.WEAPON_MODEL_PATH, enabled=config.WEAPON_MODEL_ENABLED,
        thresholds=config.WEAPON_MODEL_THRESHOLDS, interval=config.WEAPON_MODEL_INTERVAL,
        confirm_frames=config.WEAPON_MODEL_CONFIRM_FRAMES, cooldown=config.WEAPON_MODEL_COOLDOWN,
        confirm_window=getattr(config, 'WEAPON_MODEL_CONFIRM_WINDOW', 4),
        strong_score=getattr(config, 'WEAPON_MODEL_STRONG_SCORE', None),
        sensitivities=getattr(config, 'WEAPON_MODEL_SENSITIVITY', None))
