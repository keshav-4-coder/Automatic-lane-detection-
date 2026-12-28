"""Turn the network's mask into lane lines, and measure where the car is in its lane.

docs/lane.js does the same in the browser demo. Change both together.
"""
from dataclasses import dataclass

import cv2
import numpy as np

MIN_ROWS = 30    # a line must be followed for this many rows, or it is noise
MAX_JUMP = 5     # how far from its expected place a line may be in the next row
MAX_GAP = 12     # rows a line may be missing before it counts as finished


@dataclass
class Lane:
    """One line as x = f(y), known between the rows y0 (far) and y1 (near)."""
    coeffs: np.ndarray
    y0: int
    y1: int

    def x(self, y):
        """Below the last row where the line was seen, it carries on straight."""
        y = np.asarray(y, dtype=float)
        seen = np.minimum(y, self.y1)
        return np.polyval(self.coeffs, seen) + np.polyval(np.polyder(self.coeffs), self.y1) * (y - seen)


def _runs(row):
    """Middles of the unbroken stretches of lane pixels in one row."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row, [0]))))
    return (edges[::2] + edges[1::2] - 1) / 2


def find_lanes(mask):
    """Follow each line upwards, row by row.

    Lines meet near the horizon. Grouping touching pixels would join them into one shape
    and bend the fitted curve, so two lines that reach the same pixels both stop there.
    """
    rows = (np.asarray(mask) > 0).astype(np.int8)
    active, finished = [], []
    for y in range(rows.shape[0] - 1, -1, -1):
        claims = {}
        runs = _runs(rows[y])
        for track in active:
            if len(runs) == 0:
                break
            last_y, last_x = track[-1]
            back = track[max(len(track) - 15, 0)]
            slope = (last_x - back[1]) / (last_y - back[0]) if last_y != back[0] else 0.0
            expected = last_x + slope * (y - last_y)
            nearest = int(np.argmin(np.abs(runs - expected)))
            if abs(runs[nearest] - expected) <= MAX_JUMP:
                claims.setdefault(nearest, []).append(track)
        ended = [t for tracks in claims.values() if len(tracks) > 1 for t in tracks]
        for run, tracks in claims.items():
            if len(tracks) == 1:
                tracks[0].append((y, float(runs[run])))
        ended += [t for t in active if t[-1][0] - y > MAX_GAP]
        finished += [t for t in active if any(t is e for e in ended)]
        active = [t for t in active if not any(t is e for e in ended)]
        active += [[(y, float(x))] for run, x in enumerate(runs) if run not in claims]

    lanes = []
    for track in finished + active:
        if len(track) >= MIN_ROWS:
            ys, xs = np.array(track).T
            lanes.append(Lane(np.polyfit(ys, xs, 2), int(ys.min()), int(ys.max())))
    return sorted(lanes, key=lambda lane: float(lane.x(rows.shape[0] - 1)))


def own_lane(lanes, width, height):
    """The lines just left and just right of the camera, or None where there is none."""
    centre, bottom = width / 2, height - 1
    left = [lane for lane in lanes if lane.x(bottom) < centre]
    right = [lane for lane in lanes if lane.x(bottom) >= centre]
    return (left[-1] if left else None), (right[0] if right else None)


def compute_lane_offset(lanes, width, height):
    """Pixels between the camera and the middle of its lane. Above 0 means right of the middle."""
    left, right = own_lane(lanes, width, height)
    if left is None or right is None:
        return None
    return width / 2 - float(left.x(height - 1) + right.x(height - 1)) / 2


def draw_lanes(image, lanes, mask_size, colour=(255, 0, 0)):
    """Draw lines found in a mask of mask_size (width, height) on an image of any size."""
    image = np.array(image)
    height, width = image.shape[:2]
    scale = np.array([width / mask_size[0], height / mask_size[1]])
    for lane in lanes:
        ys = np.arange(lane.y0, lane.y1 + 1)
        points = np.column_stack([lane.x(ys), ys])
        points = points[(points[:, 0] >= 0) & (points[:, 0] < mask_size[0])]
        if len(points) > 1:
            line = np.round((points + 0.5) * scale).astype(np.int32)
            cv2.polylines(image, [line], False, colour, max(2, round(width / 110)), cv2.LINE_AA)
    return image
