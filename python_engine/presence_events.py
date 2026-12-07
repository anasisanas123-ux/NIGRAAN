"""Turn per-frame identities into arrival and exit log events.

A person (known name or UNK ID) is "present" on a camera while they keep being
seen. They are logged once when they arrive and once when they leave, i.e.
after not being seen on that camera for `gap` seconds. Coming back later is a
new arrival. Thread-safe: one tracker is shared by all camera workers.
"""

import threading


class PresenceTracker:
    def __init__(self, gap=30.0, transition_window=120.0):
        self.gap = float(gap)
        self.transition_window = float(transition_window)
        self.lock = threading.Lock()
        self.present = {}          # (identity, camera) -> state
        self.seen_unknowns = set()  # UNK IDs logged at least once

    def observe(self, identity, camera, now, known, track=None):
        """Record a sighting. Returns the arrival event to log, or None.

        The event is a dict with event_type ("entered", "first_seen",
        "reappeared" or "camera_transition") and previous_camera.
        """
        identity, camera = str(identity), str(camera)
        key = (identity, camera)
        with self.lock:
            state = self.present.get(key)
            if state is not None and now - state["last_seen"] <= self.gap:
                state["last_seen"] = now
                if track is not None:
                    state["track"] = str(track)
                return None
            # A new arrival on this camera. Came from another camera recently?
            previous, previous_seen = None, None
            for (other_id, other_cam), other in self.present.items():
                if other_id != identity or other_cam == camera:
                    continue
                if now - other["last_seen"] <= self.transition_window and (
                        previous_seen is None or other["last_seen"] > previous_seen):
                    previous, previous_seen = other_cam, other["last_seen"]
            if previous is not None:
                event_type = "camera_transition"
            elif known:
                event_type = "entered"
            else:
                event_type = "reappeared" if identity in self.seen_unknowns else "first_seen"
            if not known:
                self.seen_unknowns.add(identity)
            self.present[key] = {"entered": now, "last_seen": now, "known": bool(known),
                                 "track": None if track is None else str(track)}
            return {"event_type": event_type, "previous_camera": previous}

    def sweep(self, camera, now):
        """Exit events for people on `camera` not seen for longer than the gap."""
        camera = str(camera)
        exits = []
        with self.lock:
            for (identity, cam), state in list(self.present.items()):
                if cam != camera or now - state["last_seen"] <= self.gap:
                    continue
                del self.present[(identity, cam)]
                exits.append({
                    "identity": identity, "camera": cam, "known": state["known"],
                    "entered": state["entered"], "left": state["last_seen"],
                    "duration": max(0.0, state["last_seen"] - state["entered"]),
                    "track": state["track"],
                })
        return exits

    def forget_identity(self, identity):
        """Drop an identity everywhere without logging exits (an UNK that
        turned out to be an enrolled person). Returns the cameras it was on."""
        identity = str(identity)
        with self.lock:
            cameras = [cam for (ident, cam) in self.present if ident == identity]
            for cam in cameras:
                del self.present[(identity, cam)]
            self.seen_unknowns.discard(identity)
        return cameras

    def forget_unknown_on_track(self, camera, track, keep_identity):
        """Drop UNK presence on the same track once it is recognised by name,
        so the stray UNK does not later log an exit. Returns dropped IDs."""
        camera, track, keep_identity = str(camera), str(track), str(keep_identity)
        dropped = []
        with self.lock:
            for (identity, cam), state in list(self.present.items()):
                if (cam == camera and state["track"] == track and identity != keep_identity
                        and not state["known"]):
                    del self.present[(identity, cam)]
                    dropped.append(identity)
        return dropped
