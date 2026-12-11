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


def is_rejected_weak_detection(global_id, face_embedding, body_confidence, minimum):
    """True for a body-only detection too weak to be treated as a person."""
    return global_id is None and face_embedding is None and body_confidence < minimum
