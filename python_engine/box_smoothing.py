"""Steady on-screen boxes. Display only: recognition and logging use the raw
detector boxes.

The person detector's box changes by a few pixels on every frame even when
someone sits still, which makes the drawn box tremble. Per track, changes
smaller than a dead band are ignored, larger ones are followed smoothly, and
a big jump (fast movement or a different person on the track) snaps at once.
"""


def _iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class BoxSmoother:
    def __init__(self, average=0.3, follow=0.35, dead_band=0.04, min_dead_band=2.0,
                 snap_iou=0.3, forget_after=2.0):
        self.average = float(average)            # weight of each new detector box in the average
        self.follow = float(follow)              # share of a real move applied per frame
        self.dead_band = float(dead_band)        # ignored change, as a share of box size
        self.min_dead_band = float(min_dead_band)  # ignored change in pixels, at least
        self.snap_iou = float(snap_iou)          # below this overlap the box jumps
        self.forget_after = float(forget_after)  # seconds before an unseen track is dropped
        self.boxes = {}                          # key -> (averaged box, drawn box, last seen)

    def smooth(self, key, box, now):
        """Return the box to draw for `key` (for example a track and box kind).

        First the detector's boxes are averaged, which flattens frame-to-frame
        wobble; the drawn box then moves only when the average has moved by
        more than the dead band, and glides toward it.
        """
        box = [float(v) for v in box]
        previous = self.boxes.get(key)
        if previous is None or _iou(previous[0], box) < self.snap_iou:
            self.boxes[key] = (box, list(box), now)
            return [round(v) for v in box]
        averaged = [a + self.average * (b - a) for a, b in zip(previous[0], box)]
        drawn = previous[1]
        band_x = max(self.min_dead_band, self.dead_band * (averaged[2] - averaged[0]))
        band_y = max(self.min_dead_band, self.dead_band * (averaged[3] - averaged[1]))
        steady = []
        for index, (was, target) in enumerate(zip(drawn, averaged)):
            band = band_x if index % 2 == 0 else band_y
            change = target - was
            steady.append(was if abs(change) <= band else was + self.follow * change)
        self.boxes[key] = (averaged, steady, now)
        return [round(v) for v in steady]

    def forget_stale(self, now):
        for key, (_, _, seen) in list(self.boxes.items()):
            if now - seen > self.forget_after:
                del self.boxes[key]
