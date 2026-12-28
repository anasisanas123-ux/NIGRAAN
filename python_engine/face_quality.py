"""Image quality and spatial evidence checks; no model weights are changed."""
import threading
import time
import cv2
import numpy as np


def assess_quality(face, image, settings, enrollment=False):
    def rejected(reason):
        return {'accepted':False, 'reason':reason}
    box = np.asarray(face.bbox, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return rejected('invalid_box')
    x1, y1, x2, y2 = box.astype(int)
    size = getattr(settings, 'FACE_ENROLL_MIN_SIZE', 80) if enrollment else getattr(settings, 'FACE_MATCH_MIN_SIZE', 60)
    if min(x2-x1, y2-y1) < size or float(face.det_score) < getattr(settings, 'FACE_QUALITY_CONFIDENCE', .65):
        return rejected('size_or_detector_confidence')
    crop = image[max(0,y1):min(image.shape[0],y2), max(0,x1):min(image.shape[1],x2)]
    if not crop.size:
        return rejected('empty_crop')
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    light = float(gray.mean())
    if not getattr(settings, 'FACE_MIN_BRIGHTNESS', 25) <= light <= getattr(settings, 'FACE_MAX_BRIGHTNESS', 235):
        return rejected('lighting')
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    minimum = getattr(settings, 'FACE_ENROLL_MIN_SHARPNESS', 35) if enrollment else getattr(settings, 'FACE_MIN_SHARPNESS', 8)
    if not np.isfinite(sharpness) or sharpness < minimum:
        return rejected('severe_blur')
    front_limit = getattr(settings, 'FACE_MAX_POSE', 45)
    # Live matching may accept wider side views; enrollment never does.
    pose_limit = front_limit if enrollment else max(front_limit, getattr(settings, 'FACE_MAX_MATCH_POSE', front_limit))
    angle = 0.0
    pose = getattr(face, 'pose', None)
    if isinstance(pose, (list, tuple, np.ndarray)) and len(pose) >= 2:
        if not np.isfinite(pose).all():
            return rejected('pose')
        angle = max(abs(float(pose[0])), abs(float(pose[1])))
        if angle > pose_limit:
            return rejected('pose')
    soft = not enrollment and sharpness < getattr(settings, 'FACE_SOFT_SHARPNESS', 35)
    side = not enrollment and angle > front_limit
    threshold = getattr(settings, 'RECOGNITION_THRESHOLD', .55)
    margin = getattr(settings, 'FACE_MIN_MARGIN', .05)
    if soft:
        threshold = max(threshold, getattr(settings, 'FACE_SOFT_MATCH_THRESHOLD', .70))
    if side:
        threshold = max(threshold, getattr(settings, 'FACE_SIDE_MATCH_THRESHOLD', .65))
        margin = max(margin, getattr(settings, 'FACE_SIDE_MIN_MARGIN', .08))
    small = not enrollment and min(x2-x1, y2-y1) < getattr(settings, 'FACE_SMALL_SIZE', 0)
    if small:
        threshold = max(threshold, getattr(settings, 'FACE_SMALL_MATCH_THRESHOLD', .65))
        margin = max(margin, getattr(settings, 'FACE_SMALL_MIN_MARGIN', .08))
    reason = ('soft_requires_strong_match' if soft else
              'small_requires_strong_match' if small else
              'side_view_requires_strong_match' if side else 'clear')
    return {'accepted':True, 'reason':reason, 'sharpness':sharpness, 'match_threshold':threshold,
            'soft':soft, 'side':side, 'small':small, 'angle':angle, 'min_margin':margin}


def good_enough_for_new_identity(face_crop, angle, settings):
    """Whether a face may create a NEW unknown ID.

    Matching tolerates dim or turned faces, but a new identity is only made
    from a face good enough to enroll someone: large, sharp, mostly frontal
    and reasonably lit. A backlit silhouette (face in shadow in front of a
    window) passed the matching brightness minimum of 25, yet scored only
    0.37 against the enrolled person it was, and created false unknown IDs.
    """
    if face_crop is None or getattr(face_crop, 'size', 0) == 0:
        return False
    height, width = face_crop.shape[:2]
    if min(height, width) < getattr(settings, 'FACE_ENROLL_MIN_SIZE', 80):
        return False
    if angle is None or angle > getattr(settings, 'FACE_MAX_POSE', 45):
        return False
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if face_crop.ndim == 3 else face_crop
    light = float(gray.mean())
    if not getattr(settings, 'FACE_NEW_ID_MIN_BRIGHTNESS', 50) <= light <= getattr(settings, 'FACE_MAX_BRIGHTNESS', 235):
        return False
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return np.isfinite(sharpness) and sharpness >= getattr(settings, 'FACE_ENROLL_MIN_SHARPNESS', 35)


def quality(face, image, settings, enrollment=False):
    return assess_quality(face, image, settings, enrollment)['accepted']


class FaceEvidence:
    """Short-lived per-camera evidence, one-to-one IoU association per frame."""
    def __init__(self):
        self.lock = threading.Lock()
        self.tracks = {}

    @staticmethod
    def _walked(a, b):
        """The same face a moment later on a walking person.

        Between two checks (about 0.2 s) a face can move by its own width, so
        its boxes no longer overlap. Used only when both sightings matched the
        same enrolled person: close by and of similar size.
        """
        size_a, size_b = max(a[2]-a[0], a[3]-a[1]), max(b[2]-b[0], b[3]-b[1])
        if min(size_a, size_b) <= 0 or max(size_a, size_b) > 1.6 * min(size_a, size_b):
            return False
        dx, dy = (a[0]+a[2]-b[0]-b[2]) / 2, (a[1]+a[3]-b[1]-b[3]) / 2
        return (dx*dx + dy*dy) ** .5 <= 1.5 * max(size_a, size_b)

    def confirm(self, camera, observations, version, required=3, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            tracks = [t for t in self.tracks.get(camera, []) if now-t['time'] < 2 and t['version'] == version]
            used = set()
            confirmed = []
            for box, identity, *extra in observations:
                # A strong match counts one and a half times: two are enough.
                weight = 1.5 if extra and extra[0] else 1
                candidates = []
                for i, t in enumerate(tracks):
                    if i in used:
                        continue
                    a = t['box']
                    intersection = max(0,min(a[2],box[2])-max(a[0],box[0])) * max(0,min(a[3],box[3])-max(a[1],box[1]))
                    union = (a[2]-a[0])*(a[3]-a[1])+(box[2]-box[0])*(box[3]-box[1])-intersection
                    if union > 0 and intersection/union >= .4:
                        candidates.append((1 + intersection/union, i))
                    elif identity and t['identity'] == identity and self._walked(a, box):
                        candidates.append((intersection/union if union > 0 else 0, i))
                if candidates:
                    _, index = max(candidates)
                    t = tracks[index]
                    t['count'] = t['count']+weight if identity and t['identity'] == identity else weight*bool(identity)
                else:
                    index = len(tracks)
                    t = {'count': weight*bool(identity)}
                    tracks.append(t)
                used.add(index)
                t.update(box=list(box), identity=identity, time=now, version=version)
                confirmed.append(bool(identity) and t['count'] >= required)
            self.tracks[camera] = tracks[-200:]
            return confirmed
