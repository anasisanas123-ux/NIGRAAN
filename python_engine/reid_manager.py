import os
import re
import json
import time
import cv2
import threading
import numpy as np

import config
from python_engine.runtime_helpers import save_npy_atomic


class ReIDManager:

    def __init__(self):
        self.lock = threading.RLock()

        # =====================================================
        # GLOBAL GALLERY
        # =====================================================
        self.unknown_gallery = {}

        # =====================================================
        # LOCAL DEEPSORT TRACK STATE
        # =====================================================
        self.track_states = {}
        self.next_global_id = 1

        # =====================================================
        # NORMAL MATCH SETTINGS
        # =====================================================

        # Keep the conservative current operating points explicit in config
        # so a held-out evaluation can tune them without editing this class.
        self.same_camera_threshold = float(getattr(config, "REID_SAME_CAMERA_THRESHOLD", 0.85))
        self.cross_camera_threshold = float(
            getattr(
                config,
                "REID_CROSS_CAMERA_THRESHOLD",
                getattr(config, "REID_THRESHOLD", 0.88),
            )
        )
        self.same_camera_threshold = min(1.0, max(0.0, self.same_camera_threshold))
        self.cross_camera_threshold = min(1.0, max(0.0, self.cross_camera_threshold))
        self.min_margin = getattr(config, "REID_MIN_MARGIN", 0.12)
        self.confirm_frames = max(getattr(config, "REID_CONFIRM_FRAMES", 3), 3)

        # =====================================================
        # NEW PERSON SETTINGS
        # =====================================================
        self.new_id_frames = max(getattr(config, "REID_NEW_ID_FRAMES", 5), 3)
        # A body-only new ID also needs the track to have been in view this
        # long, so an enrolled person can show their face first (at the capped
        # AI rate, 8 frames is only about one second).
        self.new_id_min_seconds = float(getattr(config, "REID_NEW_ID_MIN_SECONDS", 6.0))
        self.close_up_min_seconds = float(getattr(config, "REID_CLOSE_UP_MIN_SECONDS", 2.5))
        self.swap_score = float(getattr(config, "REID_SWAP_SCORE", 0.75))
        self.swap_margin = float(getattr(config, "REID_SWAP_MARGIN", 0.10))
        self.new_person_threshold = getattr(config, "REID_NEW_PERSON_THRESHOLD", 0.50)

        # Between "clearly the same" and "clearly new": after this many samples
        # decide, instead of leaving the person without an ID.
        self.unsure_samples = int(getattr(config, "REID_UNSURE_SAMPLES", 10))
        self.unsure_match_threshold = float(getattr(config, "REID_UNSURE_MATCH_THRESHOLD", 0.72))
        self.unsure_match_margin = float(getattr(config, "REID_UNSURE_MATCH_MARGIN", 0.06))
        # A person seen this recently is standing where their track says.
        self.visible_window = 1.0
        # One person numbered separately on two cameras (see cross_camera_duplicate).
        self.cross_merge_score = float(getattr(config, "REID_CROSS_MERGE_SCORE", 0.80))
        self.cross_merge_margin = float(getattr(config, "REID_CROSS_MERGE_MARGIN", 0.06))
        self.cross_merge_alone_score = float(getattr(config, "REID_CROSS_MERGE_ALONE_SCORE", 0.88))
        self.cross_merge_samples = int(getattr(config, "REID_CROSS_MERGE_SAMPLES", 5))
        self.cross_merge_window = 600.0
        # Second rule: compare after removing what everyone on a camera shares.
        self.cross_merge_relative_score = float(getattr(config, "REID_CROSS_MERGE_RELATIVE_SCORE", 0.75))
        self.cross_merge_relative_margin = float(getattr(config, "REID_CROSS_MERGE_RELATIVE_MARGIN", 0.25))
        self.cross_merge_relative_people = int(getattr(config, "REID_CROSS_MERGE_RELATIVE_PEOPLE", 3))
        self.body_max_age = float(getattr(config, "REID_BODY_MAX_AGE_HOURS", 4.0)) * 3600.0

        # =====================================================
        # SPATIAL TRACK HANDOFF SETTINGS
        # =====================================================
        #
        # This handles:
        #
        # cam_a_4 -> UNK-001
        #
        # DeepSORT suddenly creates:
        #
        # cam_a_7
        #
        # while it is still the same physical person.
        #
        # We compare:
        #
        # 1. same camera
        # 2. very recent previous confirmed track
        # 3. bounding-box overlap / position
        # 4. OSNet body similarity
        #
        # This allows UNK-001 to transfer to cam_a_7.
        # =====================================================
        self.handoff_max_gap = getattr(config, "REID_HANDOFF_MAX_GAP", 6.0)

        # Bounding boxes overlap enough.
        self.handoff_iou_threshold = getattr(config, "REID_HANDOFF_IOU_THRESHOLD", 0.25)

        # Or their centers are very close relative to body size.
        self.handoff_center_threshold = getattr(config, "REID_HANDOFF_CENTER_THRESHOLD", 0.30)

        # Prevent very differently-sized boxes from being
        # considered the same physical person.
        self.handoff_area_ratio = getattr(config, "REID_HANDOFF_AREA_RATIO", 0.45)

        # Even noisy OSNet samples around 0.50 should prevent a
        # new UNK ID from being created when spatial continuity
        # is very strong.
        self.handoff_guard_threshold = getattr(config, "REID_HANDOFF_GUARD_THRESHOLD", 0.48)

        # We don't require a single embedding to suddenly reach
        # 0.85. We accumulate several spatially-consistent body
        # scores.
        self.handoff_average_threshold = getattr(config, "REID_HANDOFF_AVERAGE_THRESHOLD", 0.58)
        self.handoff_peak_threshold = getattr(config, "REID_HANDOFF_PEAK_THRESHOLD", 0.60)
        self.handoff_confirm_frames = max(getattr(config, "REID_HANDOFF_CONFIRM_FRAMES", 3), 3)
        self.handoff_score_window = 5

        # =====================================================
        # GALLERY SETTINGS
        # =====================================================
        self.max_gallery_embeddings = getattr(config, "REID_MAX_GALLERY_EMBEDDINGS", 20)
        self.gallery_update_threshold = max(
            getattr(config, "REID_GALLERY_UPDATE_THRESHOLD", 0.88), 0.88
        )
        self.sample_interval = getattr(config, "REID_SAMPLE_INTERVAL", 0.30)
        self.track_timeout = max(getattr(config, "REID_TRACK_TIMEOUT", 8.0), 8.0)

        # =====================================================
        # CONFIRMED TRACK REVALIDATION
        # =====================================================
        #
        # Do not release a confirmed UNK identity because of one
        # bad body crop.
        # =====================================================
        self.revalidate_threshold = getattr(config, "REID_REVALIDATE_THRESHOLD", 0.55)
        self.revalidate_frames = max(getattr(config, "REID_REVALIDATE_FRAMES", 3), 5)

        # =====================================================
        # STORAGE
        # =====================================================
        self.snapshot_dir = os.path.join(config.DATA_DIR, "snapshots")
        self.gallery_dir = os.path.join(config.DATA_DIR, "reid_gallery", getattr(config, "BODY_DATA_TAG", ""))
        self.metadata_path = os.path.join(self.gallery_dir, "gallery.json")
        os.makedirs(self.snapshot_dir, exist_ok=True)
        os.makedirs(self.gallery_dir, exist_ok=True)
        self.aliases = {}
        self._load_gallery()
        self._load_aliases()
        print("\n========================================")
        print("ReIDManager ready")
        print(f"Loaded identities       : " f"{len(self.unknown_gallery)}")
        print(f"Same-camera strong match: " f"{self.same_camera_threshold:.2f}")
        print(f"Cross-camera strong     : " f"{self.cross_camera_threshold:.2f}")
        print(f"Handoff guard           : " f"{self.handoff_guard_threshold:.2f}")
        print(f"Handoff avg match       : " f"{self.handoff_average_threshold:.2f}")
        print(f"Handoff max gap         : " f"{self.handoff_max_gap:.1f}s")
        print(f"Gallery update threshold: " f"{self.gallery_update_threshold:.2f}")
        print(
            f"Revalidation threshold  : "
            f"{self.revalidate_threshold:.2f} "
            f"x {self.revalidate_frames}"
        )
        print("========================================\n")

    # =========================================================
    # NORMALIZE
    # =========================================================

    @staticmethod
    def _normalize(embedding):
        if embedding is None:
            return None
        embedding = np.asarray(embedding, dtype=np.float32).flatten()
        if embedding.size == 0 or not np.isfinite(embedding).all():
            return None
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm <= 1e-10:
            return None
        return embedding / norm

    # =========================================================
    # COSINE SIMILARITY
    # =========================================================

    @staticmethod
    def _cosine_similarity(a, b):
        if a is None or b is None:
            return 0.0
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            return 0.0
        denominator = np.linalg.norm(a) * np.linalg.norm(b) + 1e-10
        return float(np.dot(a, b) / denominator)

    # =========================================================
    # BUILD PROTOTYPE
    # =========================================================

    def _build_prototype(self, embeddings):
        if not embeddings:
            return None
        matrix = np.stack(embeddings)
        prototype = np.mean(matrix, axis=0)
        return self._normalize(prototype)

    # =========================================================
    # FILTER EMBEDDING OUTLIERS
    # =========================================================

    def _filter_embeddings(self, embeddings):
        valid = []
        for embedding in embeddings:
            normalized = self._normalize(embedding)
            if normalized is not None:
                valid.append(normalized)
        if len(valid) <= 2:
            return valid
        prototype = self._build_prototype(valid)
        scores = [self._cosine_similarity(embedding, prototype) for embedding in valid]
        median_score = float(np.median(scores))
        cutoff = max(0.55, median_score - 0.15)
        filtered = [embedding for embedding, score in zip(valid, scores) if score >= cutoff]
        if len(filtered) >= 2:
            return filtered
        return valid

    # =========================================================
    # BBOX VALIDATION
    # =========================================================

    @staticmethod
    def _clean_bbox(bbox):
        if bbox is None:
            return None
        try:
            if len(bbox) != 4:
                return None
            x1, y1, x2, y2 = [float(value) for value in bbox]
            if x2 <= x1 or y2 <= y1:
                return None
            return [x1, y1, x2, y2]
        except Exception:
            return None

    # =========================================================
    # BBOX SPATIAL METRICS
    # =========================================================

    @staticmethod
    def _bbox_metrics(bbox_a, bbox_b):
        if bbox_a is None or bbox_b is None:
            return (0.0, 999.0, 0.0)
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b

        # -----------------------------------------------------
        # IoU
        # -----------------------------------------------------
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        iou = intersection / union if union > 0 else 0.0

        # -----------------------------------------------------
        # Center distance normalized by average body diagonal
        # -----------------------------------------------------
        acx = (ax1 + ax2) / 2.0
        acy = (ay1 + ay2) / 2.0
        bcx = (bx1 + bx2) / 2.0
        bcy = (by1 + by2) / 2.0
        center_distance = float(np.sqrt((acx - bcx) ** 2 + (acy - bcy) ** 2))
        aw = max(1.0, ax2 - ax1)
        ah = max(1.0, ay2 - ay1)
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        diagonal_a = np.sqrt(aw**2 + ah**2)
        diagonal_b = np.sqrt(bw**2 + bh**2)
        average_diagonal = max(1.0, (diagonal_a + diagonal_b) / 2.0)
        normalized_center_distance = center_distance / average_diagonal

        # -----------------------------------------------------
        # Relative body-box size
        # -----------------------------------------------------
        if area_a <= 0 or area_b <= 0:
            area_ratio = 0.0
        else:
            area_ratio = min(area_a, area_b) / max(area_a, area_b)
        return (float(iou), float(normalized_center_distance), float(area_ratio))

    # =========================================================
    # PERSISTENCE
    # =========================================================

    def _embedding_file(self, global_id):
        return os.path.join(self.gallery_dir, f"{global_id}.npy")

    def _save_identity_embeddings(self, global_id):
        identity = self.unknown_gallery.get(global_id)
        if identity is None:
            return
        embeddings = identity.get("embeddings", [])
        if not embeddings:
            return
        save_npy_atomic(self._embedding_file(global_id), np.stack(embeddings).astype(np.float32))

    def _save_metadata(self):
        metadata = {}
        for global_id, identity in self.unknown_gallery.items():
            metadata[global_id] = {
                "first_seen": identity.get("first_seen"),
                "last_seen": identity.get("last_seen"),
                "last_camera": identity.get("last_camera"),
                "cameras": sorted(list(identity.get("cameras", set()))),
                "snapshot_path": identity.get("snapshot_path"),
                "detection_count": identity.get("detection_count", 0),
            }
        temp_path = self.metadata_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)
        os.replace(temp_path, self.metadata_path)

    def _save_identity(self, global_id):
        try:
            self._save_identity_embeddings(global_id)
            self._save_metadata()
        except Exception as error:
            print(f"[REID SAVE ERROR] " f"{global_id}: " f"{error}")

    # =========================================================
    # LOAD SAVED GALLERY
    # =========================================================

    def _load_gallery(self):
        self.next_global_id = self._highest_id_file() + 1
        if not os.path.exists(self.metadata_path):
            return
        try:
            with open(self.metadata_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)
        except Exception as error:
            print(f"[REID LOAD ERROR] " f"{error}")
            return
        highest_id = 0
        for global_id, info in metadata.items():
            embedding_path = self._embedding_file(global_id)
            if not os.path.exists(embedding_path):
                continue
            try:
                data = np.load(embedding_path)
                if data.ndim == 1:
                    data = data.reshape(1, -1)
                embeddings = self._filter_embeddings(list(data))
                if not embeddings:
                    continue
                self.unknown_gallery[global_id] = {
                    "embeddings": embeddings,
                    "prototype": self._build_prototype(embeddings),
                    "first_seen": info.get("first_seen", time.time()),
                    "last_seen": info.get("last_seen", time.time()),
                    "last_camera": info.get("last_camera"),
                    "cameras": set(info.get("cameras", [])),
                    "snapshot_path": info.get("snapshot_path"),
                    "detection_count": info.get("detection_count", len(embeddings)),
                }
                match = re.search(r"UNK-(\d+)", global_id)
                if match:
                    highest_id = max(highest_id, int(match.group(1)))
            except Exception as error:
                print(f"[REID LOAD ERROR] " f"{global_id}: " f"{error}")
        self.next_global_id = max(highest_id, self._highest_id_file()) + 1

    def _highest_id_file(self):
        """The highest number ever used, so removed IDs are not given out again."""
        numbers = [0]
        base = os.path.join(config.DATA_DIR, "reid_gallery")
        for folder in {base, self.gallery_dir}:  # base: numbers used with an earlier body model
            try:
                with open(os.path.join(folder, "last_id.txt"), encoding="utf-8") as file:
                    numbers.append(int(file.read().strip() or 0))
            except (OSError, ValueError):
                pass
            if folder != self.gallery_dir and os.path.isdir(folder):
                numbers += [int(m.group(1)) for m in (re.match(r"UNK-(\d+)", n) for n in os.listdir(folder)) if m]
        return max(numbers)

    # =========================================================
    # CLEAN EXPIRED TRACK STATES
    # =========================================================

    def _cleanup_tracks(self):
        now = time.time()
        expired = []
        for track_key, state in self.track_states.items():
            age = now - state.get("last_seen", 0)
            if age > self.track_timeout:
                expired.append(track_key)
        for track_key in expired:
            self.track_states.pop(track_key, None)

    # =========================================================
    # IDENTITY SCORE
    # =========================================================

    def _identity_score(self, query, identity):
        prototype_score = self._cosine_similarity(query, identity.get("prototype"))
        individual_scores = []
        for stored in identity.get("embeddings", []):
            if stored.shape != query.shape:
                continue
            individual_scores.append(self._cosine_similarity(query, stored))
        if individual_scores:
            individual_scores.sort(reverse=True)
            sample_score = float(np.mean(individual_scores[:3]))
        else:
            sample_score = prototype_score
        return float(0.30 * prototype_score + 0.70 * sample_score)

    # =========================================================
    # RANK GALLERY
    # =========================================================

    def _rank_gallery(self, query):
        rankings = []
        for global_id, identity in self.unknown_gallery.items():
            score = self._identity_score(query, identity)
            rankings.append((global_id, score))
        rankings.sort(key=lambda item: item[1], reverse=True)
        return rankings

    # =========================================================
    # TRACK PROTOTYPE
    # =========================================================

    def _track_embedding(self, samples):
        filtered = self._filter_embeddings(samples)
        return self._build_prototype(filtered)

    # =========================================================
    # ID THRESHOLD
    # =========================================================

    def _required_threshold(self, global_id, camera_id):
        identity = self.unknown_gallery.get(global_id)
        if identity is None:
            return self.cross_camera_threshold
        if camera_id in identity.get("cameras", set()):
            return self.same_camera_threshold
        return self.cross_camera_threshold

    # =========================================================
    # UPDATE EXISTING IDENTITY
    # =========================================================

    def _update_identity(self, global_id, embedding, camera_id):
        identity = self.unknown_gallery.get(global_id)
        if identity is None:
            return False
        identity["last_seen"] = time.time()
        identity["last_camera"] = camera_id
        identity["cameras"].add(camera_id)
        score = self._cosine_similarity(embedding, identity.get("prototype"))

        # -----------------------------------------------------
        # Weak samples update metadata only.
        #
        # They do NOT enter the saved gallery.
        # -----------------------------------------------------
        if score < self.gallery_update_threshold:
            self._save_metadata()
            return False
        identity["embeddings"].append(embedding.copy())
        identity["embeddings"] = self._filter_embeddings(identity["embeddings"])
        if len(identity["embeddings"]) > self.max_gallery_embeddings:
            identity["embeddings"] = identity["embeddings"][-self.max_gallery_embeddings :]
        identity["prototype"] = self._build_prototype(identity["embeddings"])
        identity["detection_count"] += 1
        self._save_identity(global_id)
        return True

    # =========================================================
    # CREATE NEW ID
    # =========================================================

    def _in_view_long_enough(self, state, now, unsure=False):
        needed = self.new_id_min_seconds
        # Close to the camera: the face may still become readable. Unsure: they
        # half resemble a numbered person; deciding fast gave one person two IDs.
        if unsure or state.get("close_up"):
            needed = max(needed, self.close_up_min_seconds)
        return now - float(state.get("first_seen", now)) >= needed

    def _create_identity(self, embedding, camera_id, frame=None, initial_embeddings=None):
        global_id = f"UNK-" f"{self.next_global_id:03d}"
        try:
            with open(os.path.join(self.gallery_dir, "last_id.txt"), "w", encoding="utf-8") as file:
                file.write(str(self.next_global_id))
        except OSError:
            pass
        self.next_global_id += 1
        now = time.time()
        snapshot_path = None
        if frame is not None:
            try:
                snapshot_path = os.path.join(self.snapshot_dir, f"{global_id}.jpg")
                cv2.imwrite(snapshot_path, frame)
            except Exception:
                snapshot_path = None
        seed_embeddings = []
        if initial_embeddings:
            seed_embeddings.extend(initial_embeddings)
        seed_embeddings.append(embedding.copy())
        seed_embeddings = self._filter_embeddings(seed_embeddings)
        if not seed_embeddings:
            seed_embeddings = [embedding.copy()]
        if len(seed_embeddings) > self.max_gallery_embeddings:
            seed_embeddings = seed_embeddings[-self.max_gallery_embeddings :]
        self.unknown_gallery[global_id] = {
            "embeddings": [item.copy() for item in seed_embeddings],
            "prototype": self._build_prototype(seed_embeddings),
            "first_seen": now,
            "last_seen": now,
            "last_camera": camera_id,
            "cameras": {camera_id},
            "snapshot_path": snapshot_path,
            "detection_count": len(seed_embeddings),
        }
        self._save_identity(global_id)
        print(f"[REID NEW] " f"{global_id} " f"camera={camera_id}")
        return global_id

    # =========================================================
    # RESET NORMAL CANDIDATE
    # =========================================================

    @staticmethod
    def _reset_candidate(state):
        state["candidate_id"] = None
        state["candidate_count"] = 0

    # =========================================================
    # RESET HANDOFF CANDIDATE
    # =========================================================

    @staticmethod
    def _reset_handoff(state):
        state["handoff_id"] = None
        state["handoff_source"] = None
        state["handoff_scores"] = []

    # =========================================================
    # FIND SPATIAL HANDOFF
    # =========================================================

    def _find_spatial_handoff(self, query, camera_id, track_key, bbox, now):
        if bbox is None:
            return None
        candidates = []
        for other_key, other_state in self.track_states.items():
            if other_key == track_key:
                continue
            global_id = other_state.get("global_id")
            if global_id is None:
                continue
            if other_state.get("camera_id") != camera_id:
                continue
            age = now - other_state.get("last_seen", 0)
            # A track seen a moment ago is another person who is still there.
            if age <= self.visible_window or age > self.handoff_max_gap:
                continue
            previous_bbox = other_state.get("last_bbox")
            if previous_bbox is None:
                continue
            (overlap, center_distance, area_ratio) = self._bbox_metrics(bbox, previous_bbox)

            # -------------------------------------------------
            # Spatial continuity
            # -------------------------------------------------
            spatial_ok = (overlap >= self.handoff_iou_threshold) or (
                center_distance <= self.handoff_center_threshold
                and area_ratio >= self.handoff_area_ratio
            )
            if not spatial_ok:
                continue
            identity = self.unknown_gallery.get(global_id)
            if identity is None:
                continue
            embedding_score = self._identity_score(query, identity)

            # Higher IoU and smaller center distance means
            # stronger spatial evidence.
            spatial_score = max(overlap, max(0.0, 1.0 - center_distance))
            combined_score = 0.70 * embedding_score + 0.30 * spatial_score
            candidates.append(
                {
                    "global_id": global_id,
                    "source_track": other_key,
                    "embedding_score": embedding_score,
                    "iou": overlap,
                    "center_distance": center_distance,
                    "area_ratio": area_ratio,
                    "age": age,
                    "combined": combined_score,
                }
            )
        if not candidates:
            return None
        candidates.sort(key=lambda item: item["combined"], reverse=True)
        return candidates[0]

    # =========================================================
    # RECENT IDENTITY RECOVERY GUARD
    # =========================================================

    def _find_recent_identity_guard(self, query, camera_id, track_key, bbox, now):
        """
        Safety layer for broken local tracker IDs.

        This does NOT immediately assign an identity.

        It only prevents a new UNK ID from being created when
        a recently-seen identity from the same camera is still
        reasonably plausible.

        This gives the new local track time to collect a better
        track-level embedding.
        """
        if bbox is None:
            return None
        recovery_max_gap = 5.0

        # Deliberately lower than the real match threshold.
        # This is only a HOLD / WAIT threshold, not an ID match.
        recovery_min_score = 0.55
        candidates = []
        for other_key, other_state in self.track_states.items():
            if other_key == track_key:
                continue
            global_id = other_state.get("global_id")
            if global_id is None:
                continue
            if other_state.get("camera_id") != camera_id:
                continue
            age = now - other_state.get("last_seen", 0)
            if age <= self.visible_window or age > recovery_max_gap:
                continue
            previous_bbox = other_state.get("last_bbox")
            if previous_bbox is None:
                continue
            (overlap, center_distance, area_ratio) = self._bbox_metrics(bbox, previous_bbox)

            # Softer geometry than the strict handoff.
            #
            # We are NOT declaring that these are the same
            # person. We are only deciding whether it is too
            # early to create a brand-new identity.
            soft_spatial_ok = overlap >= 0.05 or (center_distance <= 0.65 and area_ratio >= 0.25)
            if not soft_spatial_ok:
                continue
            identity = self.unknown_gallery.get(global_id)
            if identity is None:
                continue
            embedding_score = self._identity_score(query, identity)
            if embedding_score < recovery_min_score:
                continue

            # More recent observations are preferred.
            time_score = max(0.0, 1.0 - age / recovery_max_gap)
            spatial_score = max(overlap, max(0.0, 1.0 - center_distance))
            combined_score = 0.65 * embedding_score + 0.20 * spatial_score + 0.15 * time_score
            candidates.append(
                {
                    "global_id": global_id,
                    "source_track": other_key,
                    "embedding_score": embedding_score,
                    "iou": overlap,
                    "center_distance": center_distance,
                    "area_ratio": area_ratio,
                    "age": age,
                    "combined": combined_score,
                }
            )
        if not candidates:
            return None
        candidates.sort(key=lambda item: item["combined"], reverse=True)
        return candidates[0]

    # =========================================================
    # PROCESS HANDOFF
    # =========================================================

    def _process_handoff(self, state, track_key, handoff, track_embedding, camera_id):
        global_id = handoff["global_id"]
        source_track = handoff["source_track"]
        score = handoff["embedding_score"]
        strong_spatial_overlap = handoff["iou"] >= 0.45

        # -----------------------------------------------------
        # Guard against duplicate UNK creation even if OSNet is
        # temporarily noisy.
        # -----------------------------------------------------
        guarded = score >= self.handoff_guard_threshold or strong_spatial_overlap
        if not guarded:
            self._reset_handoff(state)
            return (False, None, score)

        # -----------------------------------------------------
        # Accumulate several observations.
        # -----------------------------------------------------
        if state["handoff_id"] != global_id:
            state["handoff_id"] = global_id
            state["handoff_source"] = source_track
            state["handoff_scores"] = [score]
        else:
            state["handoff_scores"].append(score)
        state["handoff_scores"] = state["handoff_scores"][-self.handoff_score_window :]
        scores = state["handoff_scores"]
        average_score = float(np.mean(scores))
        peak_score = float(np.max(scores))

        # -----------------------------------------------------
        # While spatial continuity exists:
        #
        # NEVER count this track toward a new UNK identity.
        # -----------------------------------------------------
        state["new_count"] = 0
        self._reset_candidate(state)

        # -----------------------------------------------------
        # Confirm the handoff once enough evidence accumulates.
        # -----------------------------------------------------
        if (
            len(scores) >= self.handoff_confirm_frames
            and average_score >= self.handoff_average_threshold
            and peak_score >= self.handoff_peak_threshold
        ):
            state["global_id"] = global_id
            state["weak_count"] = 0
            self._update_identity(global_id, track_embedding, camera_id)
            print(
                f"[REID HANDOFF] "
                f"{source_track} "
                f"-> {track_key} "
                f"-> {global_id} "
                f"score={score:.3f} "
                f"avg={average_score:.3f} "
                f"iou={handoff['iou']:.3f} "
                f"center="
                f"{handoff['center_distance']:.3f}"
            )
            self._reset_handoff(state)
            return (True, global_id, score)
        print(
            f"[REID HANDOFF WAIT] "
            f"{track_key} "
            f"recent={global_id} "
            f"score={score:.3f} "
            f"avg={average_score:.3f} "
            f"iou={handoff['iou']:.3f} "
            f"center="
            f"{handoff['center_distance']:.3f}"
        )
        return (True, None, score)

    # =========================================================
    # NORMAL MATCH CONFIRMATION
    # =========================================================

    def _process_candidate_match(
        self, state, track_key, global_id, score, margin, track_embedding, camera_id
    ):
        state["new_count"] = 0
        self._reset_handoff(state)
        if state["candidate_id"] == global_id:
            state["candidate_count"] += 1
        else:
            state["candidate_id"] = global_id
            state["candidate_count"] = 1
        if state["candidate_count"] < self.confirm_frames:
            return (None, score)
        state["global_id"] = global_id
        state["weak_count"] = 0
        self._update_identity(global_id, track_embedding, camera_id)
        if margin is None:
            print(f"[REID MATCH] " f"{track_key} " f"-> {global_id} " f"score={score:.3f}")
        else:
            print(
                f"[REID MATCH] "
                f"{track_key} "
                f"-> {global_id} "
                f"score={score:.3f} "
                f"margin={margin:.3f}"
            )
        return (global_id, score)

    # =========================================================
    # BIND LOCAL TRACK TO GLOBAL ID FROM FACE EVIDENCE
    # =========================================================

    def release_track(self, track_key):
        """Forget which UNK a track was bound to (for example after the
        tracker moved the box onto a different person), so it is resolved
        again from fresh evidence. The identity itself is kept."""
        with self.lock:
            state = self.track_states.get(track_key)
            if state is None:
                return False
            state["global_id"] = None
            self._reset_candidate(state)
            self._reset_handoff(state)
            state["samples"] = []
            state["new_count"] = 0
            return True

    def create_from_face(self, track_key, camera_id, body_embedding, bbox=None, frame=None):
        """Create a new UNK for a track whose clear face matches nobody known.

        Body appearance cannot separate people in similar clothes (for example
        siblings in the same dress), so the body path can stay "ambiguous"
        between old IDs indefinitely. A face that matches no enrolled person
        and no existing unknown face is stronger evidence of a new person.
        Returns the track's ID, or None if the body embedding is unusable.
        """
        body_embedding = self._normalize(body_embedding)
        if body_embedding is None:
            return None
        with self.lock:
            state = self.track_states.get(track_key)
            if state and state.get("global_id"):
                return self.resolve(state["global_id"])
            global_id = self._create_identity(body_embedding, camera_id, frame=frame)
            print(f"[REID FACE NEW] {track_key} -> {global_id}")
        self.bind_track_identity(track_key, global_id, camera_id, body_embedding, bbox)
        return global_id

    def bind_track_identity(self, track_key, global_id, camera_id, body_embedding=None, bbox=None):
        """
        Bind a local BoT-SORT track to an existing unknown
        global identity when another strong modality, such as
        anonymous ArcFace recognition, confirms the identity.

        This method does NOT create a new global identity.
        """
        body_embedding = self._normalize(body_embedding)
        bbox = self._clean_bbox(bbox)
        with self.lock:
            self._cleanup_tracks()
            global_id = self.resolve(global_id)  # an ID may have been merged away
            identity = self.unknown_gallery.get(global_id)

            # Face is only allowed to bind to an identity that
            # already exists in the global unknown gallery.
            if identity is None:
                print(f"[REID FACE BIND ERROR] " f"{global_id} does not exist")
                return False
            now = time.time()
            if track_key not in self.track_states:
                self.track_states[track_key] = {
                    "samples": [],
                    "candidate_id": None,
                    "candidate_count": 0,
                    "new_count": 0,
                    "global_id": None,
                    "weak_count": 0,
                    "camera_id": camera_id,
                    "first_seen": now,
                    "last_seen": now,
                    "last_sample_time": 0.0,
                    "last_bbox": bbox,
                    "handoff_id": None,
                    "handoff_source": None,
                    "handoff_scores": [],
                }
            state = self.track_states[track_key]

            # Face evidence overrides an uncertain body-only
            # candidate for this local track.
            state["global_id"] = global_id
            state["candidate_id"] = None
            state["candidate_count"] = 0
            state["new_count"] = 0
            state["weak_count"] = 0
            state["camera_id"] = camera_id
            state["last_seen"] = now
            if bbox is not None:
                state["last_bbox"] = bbox
            self._reset_handoff(state)

            # Keep the current body observation in the LOCAL
            # tracklet, but do not automatically contaminate
            # the persistent OSNet gallery with a weak body
            # embedding.
            if body_embedding is not None:
                state["samples"].append(body_embedding.copy())
                state["samples"] = state["samples"][-8:]
                state["last_sample_time"] = now

            # Update global camera/time metadata.
            identity["last_seen"] = now
            identity["last_camera"] = camera_id
            identity.setdefault("cameras", set()).add(camera_id)
            print(f"[REID FACE BIND] " f"{track_key} " f"-> {global_id} " f"camera={camera_id}")
            return True

    def retire_identity(self, global_id, backup_dir):
        """Remove an UNK that turned out to be an enrolled person.

        Its body samples are moved to backup_dir (nothing is deleted), and any
        track still bound to it is released, so the enrolled person is never
        logged under the old unknown ID again. Returns True if it existed.
        """
        with self.lock:
            global_id = self.resolve(global_id)
            if self.unknown_gallery.pop(global_id, None) is None:
                return False
            for state in self.track_states.values():
                for field in ("global_id", "candidate_id", "handoff_id"):
                    if state.get(field) == global_id:
                        state[field] = None
            path = self._embedding_file(global_id)
            try:
                if os.path.exists(path):
                    os.makedirs(backup_dir, exist_ok=True)
                    os.replace(path, os.path.join(backup_dir, os.path.basename(path)))
                self._save_metadata()
            except Exception as error:
                print(f"[REID RETIRE SAVE ERROR] {global_id}: {error}")
            return True

    # =========================================================
    # DUPLICATE IDENTITY MERGE
    #
    # The same person can get two UNK IDs: e.g. UNK-011 from
    # the body on CCTV camera B (face too small), then UNK-012
    # on webcam A where the body looked too different, with the
    # face saved under UNK-012. Back on B, the face says UNK-012
    # while the body still strongly says UNK-011 on that same
    # camera. That disagreement on one track is the evidence
    # used to merge the two IDs into the older one.
    # =========================================================

    def resolve(self, global_id):
        """Follow merges: an ID merged away resolves to the ID it was merged into."""
        aliases = getattr(self, "aliases", {})
        seen = set()
        while global_id in aliases and global_id not in seen:
            seen.add(global_id)
            global_id = aliases[global_id]
        return global_id

    def exists(self, global_id):
        with self.lock:
            return self.resolve(global_id) in self.unknown_gallery

    def body_evidence(self, embedding, camera_id, exclude=None):
        """Best body match on this camera, ignoring `exclude`.

        Returns (global_id, score, margin) or (None, 0, 0). Only identities
        already seen on this camera are eligible, and the same-camera
        threshold applies, so a cross-camera look-alike cannot qualify.
        """
        embedding = self._normalize(embedding)
        if embedding is None:
            return (None, 0.0, 0.0)
        with self.lock:
            ranked = [(gid, score) for gid, score in self._rank_gallery(embedding) if gid != exclude]
            if not ranked:
                return (None, 0.0, 0.0)
            best_id, best_score = ranked[0]
            margin = best_score - ranked[1][1] if len(ranked) > 1 else 1.0
            identity = self.unknown_gallery.get(best_id, {})
            if camera_id not in identity.get("cameras", set()):
                return (None, best_score, margin)
            return (best_id, best_score, margin)

    def recent_body_match(self, embedding, camera_id, now, min_score, window):
        """An UNK seen on this camera within `window` seconds whose body
        strongly matches (>= min_score), or None. Used to stop one person
        whose face is briefly unclear (hand over face, turning) from being
        given a second ID while their body is plainly the same."""
        best_id, best_score, _ = self.body_evidence(embedding, camera_id)
        if best_id is None or best_score < min_score:
            return None
        with self.lock:
            last_seen = float(self.unknown_gallery.get(best_id, {}).get("last_seen", 0.0))
        return best_id if now - last_seen <= window else None

    def _active_elsewhere(self, global_id, except_track, now, window=2.0):
        return any(
            key != except_track and state.get("global_id") == global_id
            and now - state.get("last_seen", 0) <= window
            for key, state in self.track_states.items()
        )

    def _visible_cameras(self, global_id, now, window=2.0):
        return {state.get("camera_id") for state in self.track_states.values()
                if state.get("global_id") == global_id and now - state.get("last_seen", 0) <= window}

    def cross_camera_duplicate(self, same_face=None, now=None):
        """Two IDs that are very likely one person seen by two cameras, or None.

        Compares the average look of each ID, which is far more reliable than
        one crop. The two must pick each other out of everyone recently seen on
        the other camera, by a clear margin. same_face(id_a, id_b) may return
        False to veto (their faces differ). Returns (id_a, id_b, score, margin).

        A camera's light and colours make everyone on it look a little alike,
        which hides the differences between people. So when each camera has seen
        enough people, a second comparison first removes the average look of
        that camera (68 recorded scenes: right pairs joined 33% -> 46%, wrong
        pairs 0.4% -> 0.8%).
        """
        now = time.time() if now is None else now
        with self.lock:
            recent = {
                gid: identity for gid, identity in self.unknown_gallery.items()
                if now - float(identity.get("last_seen") or 0) <= self.cross_merge_window
                and identity.get("prototype") is not None
            }
            ready = [
                gid for gid, identity in recent.items()
                if len(identity.get("cameras", ())) == 1
                and len(identity["embeddings"]) >= self.cross_merge_samples
            ]
            seen_on = {}
            for gid, identity in recent.items():
                for camera in identity.get("cameras", ()):
                    seen_on.setdefault(camera, []).append(gid)
            relative = {}  # camera -> {id: look without the camera's average}
            for camera, gids in seen_on.items():
                if len(gids) < self.cross_merge_relative_people:
                    continue
                looks = np.stack([self._normalize(recent[gid]["prototype"]) for gid in gids])
                looks = looks - looks.mean(axis=0)
                relative[camera] = dict(zip(gids, looks))
            for id_a in ready:
                camera_a = next(iter(recent[id_a]["cameras"]))
                for id_b in ready:
                    camera_b = next(iter(recent[id_b]["cameras"]))
                    if camera_a >= camera_b:
                        continue
                    look = lambda x, y: self._cosine_similarity(recent[x]["prototype"], recent[y]["prototype"])
                    score = look(id_a, id_b)
                    if score < min(self.cross_merge_score, self.cross_merge_relative_score):
                        continue
                    rivals = [look(id_a, gid) for gid, identity in recent.items()
                              if gid not in (id_a, id_b) and camera_b in identity.get("cameras", ())]
                    rivals += [look(id_b, gid) for gid, identity in recent.items()
                               if gid not in (id_a, id_b) and camera_a in identity.get("cameras", ())]
                    # Nobody to compare with: the look alone must be very close.
                    margin = score - max(rivals) if rivals else 0.0
                    accepted = score >= self.cross_merge_score and (
                        margin >= self.cross_merge_margin if rivals else score >= self.cross_merge_alone_score)
                    if not accepted and camera_a in relative and camera_b in relative:
                        on_a, on_b = relative[camera_a], relative[camera_b]
                        other = [self._cosine_similarity(on_a[id_a], look_b)
                                 for gid, look_b in on_b.items() if gid not in (id_a, id_b)]
                        other += [self._cosine_similarity(look_a, on_b[id_b])
                                  for gid, look_a in on_a.items() if gid not in (id_a, id_b)]
                        relative_margin = self._cosine_similarity(on_a[id_a], on_b[id_b]) - max(other)
                        accepted = (score >= self.cross_merge_relative_score
                                    and relative_margin >= self.cross_merge_relative_margin)
                        margin = relative_margin
                    if not accepted:
                        continue
                    if same_face is not None and same_face(id_a, id_b) is False:
                        continue
                    return (id_a, id_b, score, margin)
        return None

    def merge_identities(self, id_a, id_b, reason="", current_track=None):
        """Merge two UNK identities into the older one (lower number).

        Returns (keep_id, dropped_id) or None when the merge is refused:
        unknown IDs, the same ID, or both IDs visible right now as two
        different people.
        """
        with self.lock:
            id_a, id_b = self.resolve(id_a), self.resolve(id_b)
            if id_a == id_b or id_a not in self.unknown_gallery or id_b not in self.unknown_gallery:
                return None
            number = lambda gid: int(re.search(r"(\d+)", gid).group(1)) if re.search(r"(\d+)", gid) else 10**9
            keep_id, drop_id = sorted((id_a, id_b), key=number)
            now = time.time()
            # Two people in one picture are two people. The same person can be
            # visible on two cameras at once when their views overlap.
            if (self._active_elsewhere(keep_id, current_track, now)
                    and self._active_elsewhere(drop_id, current_track, now)
                    and self._visible_cameras(keep_id, now) & self._visible_cameras(drop_id, now)):
                print(f"[REID MERGE REFUSED] {keep_id} and {drop_id} are both visible now")
                return None
            keep, drop = self.unknown_gallery[keep_id], self.unknown_gallery.pop(drop_id)
            combined = self._filter_embeddings(list(keep["embeddings"]) + list(drop["embeddings"]))
            if combined:
                keep["embeddings"] = combined[-self.max_gallery_embeddings:]
                keep["prototype"] = self._build_prototype(keep["embeddings"])
            keep["cameras"] = set(keep.get("cameras", set())) | set(drop.get("cameras", set()))
            keep["first_seen"] = min(keep.get("first_seen", now), drop.get("first_seen", now))
            if drop.get("last_seen", 0) > keep.get("last_seen", 0):
                keep["last_seen"], keep["last_camera"] = drop["last_seen"], drop.get("last_camera")
            keep["detection_count"] = keep.get("detection_count", 0) + drop.get("detection_count", 0)
            keep["snapshot_path"] = keep.get("snapshot_path") or drop.get("snapshot_path")
            for state in self.track_states.values():
                for field in ("global_id", "candidate_id", "handoff_id"):
                    if state.get(field) == drop_id:
                        state[field] = keep_id
            self.aliases = getattr(self, "aliases", {})
            self.aliases[drop_id] = keep_id
            for old, new in list(self.aliases.items()):
                if new == drop_id:
                    self.aliases[old] = keep_id
            try:
                if os.path.exists(self._embedding_file(drop_id)):
                    os.remove(self._embedding_file(drop_id))
                self._save_identity(keep_id)
                self._save_aliases()
            except Exception as error:
                print(f"[REID MERGE SAVE ERROR] {error}")
            print(f"[REID MERGE] {drop_id} -> {keep_id} {reason}")
            return (keep_id, drop_id)

    def _aliases_path(self):
        return os.path.join(self.gallery_dir, "aliases.json")

    def _save_aliases(self):
        temp = self._aliases_path() + ".tmp"
        with open(temp, "w", encoding="utf-8") as file:
            json.dump(getattr(self, "aliases", {}), file, indent=2)
        os.replace(temp, self._aliases_path())

    def _load_aliases(self):
        try:
            with open(self._aliases_path(), "r", encoding="utf-8") as file:
                data = json.load(file)
            self.aliases = {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, ValueError):
            self.aliases = {}

    # =========================================================
    # CAMERA SESSION TRACK RESET
    # =========================================================
    def reset_camera_tracks(self, camera_id):
        """
        Clear temporary per-camera track state only.
        Persistent UNK identities and galleries remain intact.
        """
        camera_id = str(camera_id)
        prefix = f"{camera_id}_"
        with self.lock:
            track_states = getattr(self, "track_states", {})
            stale_keys = [
                key
                for key, state in list(track_states.items())
                if (
                    str(key).startswith(prefix)
                    or (isinstance(state, dict) and str(state.get("camera_id")) == camera_id)
                )
            ]
            for key in stale_keys:
                track_states.pop(key, None)
        print(f"[REID CAMERA RESET] " f"{camera_id} " f"tracks={len(stale_keys)}")
        return len(stale_keys)

    def find_or_create(self, embedding, camera_id, track_key, frame=None, bbox=None, snapshot=None,
                       close_up=False):
        embedding = self._normalize(embedding)
        if embedding is None:
            return (None, 0.0)
        bbox = self._clean_bbox(bbox)
        with self.lock:
            self._cleanup_tracks()
            now = time.time()

            # =================================================
            # INITIALIZE TRACK
            # =================================================
            if track_key not in self.track_states:
                self.track_states[track_key] = {
                    "samples": [],
                    "candidate_id": None,
                    "candidate_count": 0,
                    "new_count": 0,
                    "global_id": None,
                    "weak_count": 0,
                    "camera_id": camera_id,
                    "first_seen": now,
                    "last_seen": now,
                    "last_sample_time": 0.0,
                    "last_bbox": bbox,
                    "handoff_id": None,
                    "handoff_source": None,
                    "handoff_scores": [],
                }
            state = self.track_states[track_key]
            state["camera_id"] = camera_id
            state["last_seen"] = now
            state["close_up"] = bool(close_up)
            if bbox is not None:
                state["last_bbox"] = bbox

            # =================================================
            # SAMPLE EMBEDDING
            # =================================================
            sampled = False
            if now - state["last_sample_time"] >= self.sample_interval:
                sampled = True
                state["last_sample_time"] = now
                state["samples"].append(embedding.copy())
                if len(state["samples"]) > 8:
                    state["samples"] = state["samples"][-8:]
            track_embedding = self._track_embedding(state["samples"])
            if track_embedding is None:
                track_embedding = embedding

            # =================================================
            # ALREADY CONFIRMED GLOBAL ID
            # =================================================
            if state["global_id"] is not None:
                global_id = state["global_id"]
                identity = self.unknown_gallery.get(global_id)
                if identity is not None:
                    score = self._identity_score(track_embedding, identity)

                    # -----------------------------------------
                    # Weak confirmed track
                    # -----------------------------------------
                    if score < self.revalidate_threshold:

                        # NIGRAAN_REVALIDATION_SAMPLE_GUARD
                        # Count only a genuinely new OSNet sample.
                        if sampled:
                            state["weak_count"] += 1
                        if state["weak_count"] >= self.revalidate_frames:
                            print(
                                f"[REID RELEASE] "
                                f"{track_key} "
                                f"dropped "
                                f"{global_id} "
                                f"score={score:.3f}"
                            )
                            state["global_id"] = None
                            state["weak_count"] = 0
                            state["new_count"] = 0
                            state["samples"] = [embedding.copy()]
                            state["last_sample_time"] = now
                            track_embedding = embedding.copy()
                            sampled = True
                            self._reset_candidate(state)
                            self._reset_handoff(state)
                        else:
                            return (global_id, score)
                    else:
                        state["weak_count"] = 0
                        if sampled:
                            self._update_identity(global_id, track_embedding, camera_id)
                        return (global_id, score)

            # =================================================
            # DON'T COUNT SAME SAMPLE MULTIPLE TIMES
            # =================================================
            if not sampled:
                return (None, 0.0)

            # =================================================
            # EMPTY GALLERY
            # =================================================
            if not self.unknown_gallery:
                state["new_count"] += 1
                first_required = min(self.new_id_frames, 5)
                if state["new_count"] < first_required or not self._in_view_long_enough(state, now):
                    return (None, 0.0)
                new_id = self._create_identity(
                    embedding=track_embedding,
                    camera_id=camera_id,
                    frame=frame,
                    initial_embeddings=state["samples"],
                )
                state["global_id"] = new_id
                return (new_id, 0.0)

            # =================================================
            # SPATIAL DEEPSORT HANDOFF
            # =================================================
            spatial_handoff = self._find_spatial_handoff(
                query=track_embedding, camera_id=camera_id, track_key=track_key, bbox=bbox, now=now
            )
            if spatial_handoff is not None:
                (handoff_guarded, handoff_global_id, handoff_score) = self._process_handoff(
                    state=state,
                    track_key=track_key,
                    handoff=spatial_handoff,
                    track_embedding=track_embedding,
                    camera_id=camera_id,
                )
                if handoff_guarded:
                    if handoff_global_id is not None:
                        return (handoff_global_id, handoff_score)

                    # Important:
                    #
                    # Spatially this still looks like the recent
                    # person, but we do not have enough evidence
                    # to confirm yet.
                    #
                    # DO NOT create UNK-002.
                    return (None, handoff_score)
            else:
                self._reset_handoff(state)

            # =================================================
            # RECENT IDENTITY RECOVERY GUARD
            # =================================================
            #
            # Strict spatial handoff may fail when BoT-SORT
            # changes the box significantly near frame edges,
            # after partial occlusion, or after an ID switch.
            #
            # Do NOT immediately create UNK-002 if a recently
            # seen identity is still reasonably plausible.
            # =================================================
            recent_guard = self._find_recent_identity_guard(
                query=track_embedding, camera_id=camera_id, track_key=track_key, bbox=bbox, now=now
            )
            if recent_guard is not None:
                recovery_score = recent_guard["embedding_score"]

                # If appearance is already strong enough,
                # allow the normal gallery matching logic below
                # to make the real identity decision.
                #
                # Otherwise HOLD this local track temporarily
                # instead of counting it toward UNK-002.
                if recovery_score < self.same_camera_threshold:
                    state["new_count"] = 0
                    self._reset_candidate(state)
                    print(
                        f"[REID RECOVERY WAIT] "
                        f"{track_key} "
                        f"recent="
                        f"{recent_guard['global_id']} "
                        f"score="
                        f"{recovery_score:.3f} "
                        f"age="
                        f"{recent_guard['age']:.2f}s "
                        f"iou="
                        f"{recent_guard['iou']:.3f} "
                        f"center="
                        f"{recent_guard['center_distance']:.3f}"
                    )
                    return (None, recovery_score)

            # =================================================
            # GALLERY RANKING
            #
            # Only identities this person could be right now: not
            # someone standing elsewhere in this camera's view, and
            # not someone last seen hours ago (clothes change, so
            # an old body sample says nothing).
            # =================================================
            rankings, duplicate_of = self._eligible_rankings(
                track_embedding, camera_id, track_key, bbox, now
            )
            if duplicate_of is not None:
                # A second box on a person who already has an ID.
                state["new_count"] = 0
                self._reset_candidate(state)
                return (None, 0.0)
            best_id, best_score = rankings[0] if rankings else (None, 0.0)
            second_score = rankings[1][1] if len(rankings) > 1 else 0.0
            margin = best_score - second_score

            # CLEAR EXISTING MATCH
            if (
                best_id is not None
                and best_score >= self._required_threshold(best_id, camera_id)
                and margin >= self.min_margin
            ):
                state["unsure_count"] = 0
                return self._process_candidate_match(
                    state=state,
                    track_key=track_key,
                    global_id=best_id,
                    score=best_score,
                    margin=margin,
                    track_embedding=track_embedding,
                    camera_id=camera_id,
                )
            self._reset_candidate(state)

            # POSSIBLE EXISTING IDENTITY: wait for more views, but not
            # forever. People used to stay plain "Unknown" for as long
            # as they were in view when the score was in between.
            if best_score >= self.new_person_threshold:
                state["new_count"] = 0
                state["unsure_count"] = state.get("unsure_count", 0) + 1
                if (
                    state["unsure_count"] < self.unsure_samples
                    or not self._in_view_long_enough(state, now, unsure=True)
                ):
                    return (None, best_score)
                if (
                    best_score >= self.unsure_match_threshold
                    and margin >= self.unsure_match_margin
                ):
                    state["global_id"] = best_id
                    state["unsure_count"] = 0
                    self._update_identity(best_id, track_embedding, camera_id)
                    print(f"[REID MATCH] {track_key} -> {best_id} score={best_score:.3f} "
                          f"margin={margin:.3f} after {self.unsure_samples} samples")
                    return (best_id, best_score)
                reason = "no clear match"
            else:
                state["new_count"] += 1
                if (
                    state["new_count"] < self.new_id_frames
                    or not self._in_view_long_enough(state, now)
                ):
                    return (None, best_score)
                reason = "new person"
            new_id = self._create_identity(
                embedding=track_embedding,
                camera_id=camera_id,
                frame=frame,
                initial_embeddings=state["samples"],
            )
            print(f"[REID CREATE] {track_key} -> {new_id} {reason}, "
                  f"best={best_id}:{best_score:.3f}")
            state["global_id"] = new_id
            state["unsure_count"] = 0
            return (new_id, best_score)

    # =========================================================
    # WHO IS VISIBLE NOW
    # =========================================================

    def touch_tracks(self, camera_id, tracks, now=None):
        """Tell the manager which confirmed tracks are visible in this frame.

        tracks: {track_key: (global_id, bbox)}. Confirmed tracks no longer go
        through find_or_create, so without this their position was forgotten
        after track_timeout and a broken track could not get its ID back.
        """
        now = time.time() if now is None else now
        with self.lock:
            for track_key, (global_id, bbox) in tracks.items():
                global_id = self.resolve(global_id)
                identity = self.unknown_gallery.get(global_id)
                if identity is None:
                    continue
                state = self.track_states.setdefault(track_key, self._new_state(camera_id, now))
                state["global_id"] = global_id
                state["camera_id"] = camera_id
                state["last_seen"] = now
                state["last_bbox"] = self._clean_bbox(bbox) or state.get("last_bbox")
                identity["last_seen"] = now
                identity["last_camera"] = camera_id

    @staticmethod
    def _new_state(camera_id, now, bbox=None):
        return {
            "samples": [], "candidate_id": None, "candidate_count": 0, "new_count": 0,
            "global_id": None, "weak_count": 0, "camera_id": camera_id, "first_seen": now,
            "last_seen": now, "last_sample_time": 0.0, "last_bbox": bbox,
            "handoff_id": None, "handoff_source": None, "handoff_scores": [],
        }

    def _eligible_rankings(self, query, camera_id, track_key, bbox, now):
        """Gallery ranking without identities this track cannot be.

        Returns (rankings, duplicate_of). duplicate_of is the ID of a visible
        person whose box nearly coincides with this one.
        """
        visible = set()
        for key, state in self.track_states.items():
            if (key == track_key or state.get("global_id") is None
                    or state.get("camera_id") != camera_id
                    or now - state.get("last_seen", 0) > self.visible_window):
                continue
            other = state.get("last_bbox")
            if bbox is not None and other is not None and self._bbox_metrics(bbox, other)[0] >= 0.60:
                return ([], state["global_id"])
            visible.add(state["global_id"])
        return ([
            (gid, score) for gid, score in self._rank_gallery(query)
            if gid not in visible
            and now - float(self.unknown_gallery[gid].get("last_seen") or 0) <= self.body_max_age
        ], None)

    def learn_view(self, global_id, embedding, camera_id):
        """Store another view of a person whose track is already confirmed.

        The track itself proves it is the same person, so side and back views
        are kept too; before, only near-copies of the first view were stored
        and people were not recognised when they came back facing away.
        Returns False when the crop clearly looks like somebody else.
        """
        embedding = self._normalize(embedding)
        if embedding is None:
            return True
        with self.lock:
            identity = self.unknown_gallery.get(self.resolve(global_id))
            if identity is None:
                return True
            own = self._identity_score(embedding, identity)
            nearest = max((self._cosine_similarity(embedding, e) for e in identity["embeddings"]), default=0.0)
            now = time.time()
            other = max((score for gid, score in self._rank_gallery(embedding)
                         if gid != self.resolve(global_id)
                         and now - float(self.unknown_gallery[gid].get("last_seen") or 0) <= self.body_max_age),
                        default=0.0)
            if own < self.new_person_threshold:
                return other < own + self.min_margin
            # The tracker can jump to somebody walking past. Storing that look here
            # would teach this ID the wrong person and hide the mistake for good.
            if other >= self.swap_score and other >= own + self.swap_margin:
                return False
            if other > own:
                return True  # not sure: keep the ID, learn nothing
            if nearest < 0.92:
                identity["embeddings"].append(embedding.copy())
                if len(identity["embeddings"]) > self.max_gallery_embeddings:
                    # Keep the first samples (surest) and the newest views.
                    del identity["embeddings"][3]
                identity["prototype"] = self._build_prototype(identity["embeddings"])
                identity["detection_count"] = identity.get("detection_count", 0) + 1
                self._save_identity(self.resolve(global_id))
            return True

    def clear(self, backup_dir=None):
        """Forget every unknown person. Files are moved to backup_dir, if given.

        Numbering continues, so an old log entry can never be mistaken for a
        new person with the same ID. Returns the IDs removed.
        """
        with self.lock:
            removed = list(self.unknown_gallery)
        for global_id in removed:
            self.remove(global_id, backup_dir)
        with self.lock:
            self.track_states.clear()
            self.aliases = {}
            self._save_aliases()
        return removed

    def remove(self, global_id, backup_dir=None):
        """Forget one unknown person. Returns True if they existed."""
        with self.lock:
            global_id = self.resolve(global_id)
            if self.unknown_gallery.pop(global_id, None) is None:
                return False
            for key in [k for k, state in self.track_states.items() if state.get("global_id") == global_id]:
                self.track_states.pop(key, None)
            for old in [old for old, new in self.aliases.items() if new == global_id]:
                self.aliases.pop(old, None)
            for path in (self._embedding_file(global_id),
                         os.path.join(self.snapshot_dir, f"{global_id}.jpg")):
                if not os.path.exists(path):
                    continue
                if backup_dir:
                    os.makedirs(backup_dir, exist_ok=True)
                    os.replace(path, os.path.join(backup_dir, os.path.basename(path)))
                else:
                    os.remove(path)
            self._save_metadata()
            return True

    # =========================================================
    # CAMERAS FOR GLOBAL ID
    # =========================================================

    def get_cameras_for(self, global_id):
        with self.lock:
            identity = self.unknown_gallery.get(self.resolve(global_id))
            if identity is None:
                return []
            return list(identity.get("cameras", set()))

    # =========================================================
    # SNAPSHOT PATH
    # =========================================================

    def get_snapshot_path(self, global_id):
        with self.lock:
            identity = self.unknown_gallery.get(self.resolve(global_id))
            if identity is None:
                return None
            return identity.get("snapshot_path")

    # =========================================================
    # DEBUG / STATUS
    # =========================================================

    def get_all(self):
        with self.lock:
            result = {}
            for global_id, identity in self.unknown_gallery.items():
                result[global_id] = {
                    "first_seen": identity.get("first_seen"),
                    "last_seen": identity.get("last_seen"),
                    "last_camera": identity.get("last_camera"),
                    "cameras": list(identity.get("cameras", set())),
                    "detection_count": identity.get("detection_count", 0),
                    "embedding_count": len(identity.get("embeddings", [])),
                    "snapshot_path": identity.get("snapshot_path"),
                }
            return result
