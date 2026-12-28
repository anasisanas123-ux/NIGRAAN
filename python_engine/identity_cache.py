"""Keep local tracking caches consistent with live enrollment and removal."""

import numpy as np


def invalidate_inactive(recognizer, confirmed, locked):
    for cache in (confirmed, locked):
        for key, entry in list(cache.items()):
            identity = entry.get('student_id')
            if identity is not None and not recognizer.is_identity_active(identity):
                cache.pop(key, None)


def needs_face_check(entry, gallery_version, now, interval):
    if not entry or entry.get('global_id') is None:
        return True
    return (entry.get('gallery_version', -1) != gallery_version
            or now - entry.get('last_face_check', -float('inf')) >= interval)


def update_pending_hold(holds, key, face_pending, now, seconds):
    """Return whether a track is confirming an enrolled face.

    face_pending is True or False when a face was evaluated this frame, and
    None for a body-only frame, which only inherits a hold that has not expired.
    """
    for held_key, until in list(holds.items()):
        if until <= now:
            holds.pop(held_key, None)
    if face_pending is None:
        return key in holds
    if face_pending:
        holds[key] = now + seconds
        return True
    holds.pop(key, None)
    return False


def returned_elsewhere(last, box, now, max_gap=1.0, min_overlap=0.5, frame_width=None):
    """True when a track comes back after a gap in a clearly different place or size.

    The tracker keeps a lost track for seconds and may give it to the next person
    who appears: someone walking in was shown with the name of the person who had
    just walked out. last is {"bbox", "time"} of the previous sighting, or None.
    With frame_width, a gap at the left or right edge of the picture counts too:
    people leave and arrive at the same spot there.
    """
    if not last or box is None or now - last["time"] <= max_gap:
        return False
    a, b = last["bbox"], box
    if frame_width:
        near = 0.02 * frame_width
        for left, right in ((a[0], a[2]), (b[0], b[2])):
            if (left <= near) != (right >= frame_width - near):  # one side only: not a close-up
                return True
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, width) * max(0, height)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return union <= 0 or inter / union < min_overlap


def face_contradicts_identity(counts, key, own_score, max_score, required):
    """True once a track's face fails to match its own unknown ID `required`
    checks in a row (the tracker probably moved the box onto someone else).

    own_score is the face's best similarity to that ID's stored faces, or
    None when the ID has no stored faces, which neither confirms nor refutes.
    """
    if own_score is None:
        return False
    if own_score >= max_score:
        counts.pop(key, None)
        return False
    count = counts.get(key, 0) + 1
    if count >= required:
        counts.pop(key, None)
        return True
    counts[key] = count
    return False


def update_novel_face(counts, key, enrolled_score, unknown_score, now, max_score, required, window,
                      embedding=None, min_consistency=None):
    """Count consecutive face checks of a track that match nobody known.

    Returns True once `required` checks in a row, each within `window`
    seconds of the previous one, scored below `max_score` against every
    enrolled person and every existing unknown face. Any matching check, or a
    gap longer than the window, starts the count again.

    With `embedding` and `min_consistency`, the counted faces must also match
    each other: a face half-hidden behind a hand or cloth changes from check
    to check and is not enough to declare a new person.
    """
    for other, entry in list(counts.items()):
        if now - entry[1] > window:
            counts.pop(other, None)
    if enrolled_score >= max_score or unknown_score >= max_score:
        counts.pop(key, None)
        return False
    count, _, faces = counts.get(key, (0, now, []))
    if embedding is not None and min_consistency is not None:
        emb = np.asarray(embedding, dtype=np.float32)
        emb = emb / max(float(np.linalg.norm(emb)), 1e-9)
        if any(float(np.dot(emb, earlier)) < min_consistency for earlier in faces):
            count, faces = 0, []           # inconsistent: start again from this face
        faces = faces + [emb]
    count += 1
    if count >= required:
        counts.pop(key, None)
        return True
    counts[key] = (count, now, faces)
    return False


def contested_track_keys(boxes, min_overlap, identities=None):
    """Keys whose box overlaps another box by at least min_overlap.

    Overlap is intersection over the smaller box, so a person passing in front
    of a smaller (seated or distant) person counts even when IoU is low.
    Two boxes already holding the same identity are duplicate tracks of one
    person, not two people, so they do not contest each other.
    """
    identities = identities or {}
    keys = list(boxes)
    contested = set()
    for index, first in enumerate(keys):
        ax1, ay1, ax2, ay2 = boxes[first]
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        for second in keys[index + 1:]:
            identity = identities.get(first)
            if identity is not None and identity == identities.get(second):
                continue
            bx1, by1, bx2, by2 = boxes[second]
            area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
            smaller = min(area_a, area_b)
            if smaller <= 0:
                continue
            width = max(0, min(ax2, bx2) - max(ax1, bx1))
            height = max(0, min(ay2, by2) - max(ay1, by1))
            if width * height / smaller >= min_overlap:
                contested.update((first, second))
    return contested


def heavily_overlapped(boxes, max_covered):
    """Keys whose own box is covered by one other box by more than max_covered."""
    covered = set()
    for key, (ax1, ay1, ax2, ay2) in boxes.items():
        area = max(1, (ax2 - ax1) * (ay2 - ay1))
        for other, (bx1, by1, bx2, by2) in boxes.items():
            if other != key and (max(0, min(ax2, bx2) - max(ax1, bx1))
                                 * max(0, min(ay2, by2) - max(ay1, by1))) / area > max_covered:
                covered.add(key)
                break
    return covered


def is_rejected_weak_detection(global_id, face_embedding, body_confidence, minimum):
    """True for a body-only detection too weak to be treated as a person."""
    return global_id is None and face_embedding is None and body_confidence < minimum
