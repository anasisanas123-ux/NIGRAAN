"""Existing identity continuity settings, unchanged by the refactor."""

# Was 0.50 with the earlier people model; the fine-tuned one gives partly hidden
# people 0.3-0.6 and few false boxes above 0.40.
NEW_UNK_MIN_BODY_CONF = 0.40

# Siblings scored up to 0.50 against each other: holding a new face
# below 0.58 blocked distinct children from getting their own IDs.
ANON_FACE_HOLD_MIN_SCORE = 0.58

ANON_FACE_HOLD_MIN_MARGIN = 0.08

ANON_FACE_HOLD_STRONG_SCORE = 0.66

ANON_FACE_HOLD_SECONDS = 4.0

ANON_FACE_HOLD_STALE_SECONDS = 1.0

# People smaller than this share of the picture height get no unknown ID. Was
# 0.30, which left everyone at the far end of a corridor as plain "Unknown";
# body matching was measured down to 0.15 (see REID_SAME_CAMERA_THRESHOLD).
FAR_PERSON_MIN_HEIGHT_RATIO = 0.15

# Merging two IDs cannot be undone, so it needs stronger body evidence than a match.
MERGE_MIN_BODY_SCORE = 0.85
MERGE_MIN_BODY_MARGIN = 0.12

SAME_CAM_CONTINUITY_TTL = 3.0

SAME_CAM_CONTINUITY_MIN_BODY_SCORE = 0.62

SAME_CAM_CONTINUITY_MIN_BODY_MARGIN = 0.18

SAME_CAM_CONTINUITY_MAX_CENTER = 0.38

SAME_CAM_CONTINUITY_MIN_AREA_RATIO = 0.25
