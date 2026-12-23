"""Lane detection on full-size images and videos.

Wraps the project's predict_mask / draw_lane_curves / compute_lane_offset so results
are drawn at the original resolution instead of the model's small input size.
"""
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image

# PIL order (width, height). The original app fed the model this size, so keep it:
# changing it without retraining would make predictions worse.
MODEL_SIZE = (256, 512)


@dataclass
class Result:
    image: np.ndarray            # RGB, original size, lanes drawn
    mask: np.ndarray             # bool, original size
    lanes: int
    offset_pct: Optional[float]  # % of image width; + means camera is right of lane centre
    overlay: tuple               # (colours, bool area), reused on skipped video frames


def paint(frame, overlay):
    colours, area = overlay
    out = frame.copy()
    out[area] = colours[area]
    return out


class UNetDetector:
    name = "U-Net model"

    def __init__(self, checkpoint):
        import torch
        from inference.checkpoint import usable_checkpoint
        from inference.predict import load_model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        path = usable_checkpoint(checkpoint)
        try:
            self.model = load_model(path, device=self.device)
        finally:
            if path != checkpoint:
                os.unlink(path)

    def detect(self, frame):
        import torch
        from inference.postprocess import compute_lane_offset, draw_lane_curves
        from inference.predict import predict_mask

        height, width = frame.shape[:2]
        small = Image.fromarray(frame).resize(MODEL_SIZE)
        array = np.asarray(small, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)

        mask = np.asarray(predict_mask(self.model, tensor))
        # Hand over a copy, in case the drawing function changes its input.
        drawn, curves = draw_lane_curves(small.copy(), mask)
        drawn = np.asarray(drawn)

        mask_h, mask_w = mask.shape[:2]
        offset = compute_lane_offset(curves, mask_w, mask_h)
        offset_pct = None
        if offset is not None:
            # Work out which way the function counts as positive: pretend the image is
            # wider, which moves the camera centre right, and see if the value rises.
            shifted = compute_lane_offset(curves, mask_w + 20, mask_h)
            sign = -1 if shifted is not None and shifted < offset else 1
            offset_pct = sign * float(offset) / mask_w * 100

        changed = np.abs(drawn.astype(np.int16) - np.asarray(small).astype(np.int16)).sum(axis=2) > 24
        area = cv2.resize(changed.astype(np.float32), (width, height)) > 0.5
        colours = cv2.resize(drawn, (width, height), interpolation=cv2.INTER_NEAREST)
        overlay = (colours, area)

        limit = 0.5 if mask.max(initial=0) <= 1 else 127
        binary = (mask > limit).astype(np.uint8)
        full_mask = cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST) > 0
        lanes = sum(curve is not None for curve in curves) if curves is not None else 0
        return Result(paint(frame, overlay), full_mask, lanes, offset_pct, overlay)


class ClassicDetector:
    """Edge and line detection with OpenCV. Needs no model; finds straight ego-lane lines."""

    name = "OpenCV lines"

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = 640 / width
        small = cv2.resize(frame, (640, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0), 60, 160)
        road = np.zeros_like(edges)
        shape = np.array([[(0, h), (int(w * .40), int(h * .58)), (int(w * .60), int(h * .58)), (w, h)]], np.int32)
        cv2.fillPoly(road, shape, 255)
        found = cv2.HoughLinesP(edges & road, 2, np.pi / 180, 45, minLineLength=35, maxLineGap=90)

        sides = {"left": [], "right": []}
        for x1, y1, x2, y2 in (found.reshape(-1, 4) if found is not None else []):
            if y1 == y2:
                continue
            slope = (x2 - x1) / (y2 - y1)  # x as a function of y
            if abs(slope) > 2.5:
                continue
            bottom = x1 + slope * (h - y1)
            length = float(np.hypot(x2 - x1, y2 - y1))
            if slope < 0 and bottom < w / 2:
                sides["left"].append((slope, bottom, length))
            elif slope > 0 and bottom > w / 2:
                sides["right"].append((slope, bottom, length))

        layer = np.zeros((height, width), np.uint8)
        bottoms = {}
        for side, lines in sides.items():
            if not lines:
                continue
            slope, bottom, length = np.array(lines).T
            slope, bottom = np.average(slope, weights=length), np.average(bottom, weights=length)
            bottoms[side] = bottom
            top_y = h * .62
            start = (round(bottom / scale), height - 1)
            end = (round((bottom + slope * (top_y - h)) / scale), round(top_y / scale))
            cv2.line(layer, start, end, 255, max(4, width // 160))

        offset_pct = None
        if len(bottoms) == 2:
            offset_pct = float((w / 2 - (bottoms["left"] + bottoms["right"]) / 2) / w * 100)
        area = layer > 0
        colours = np.empty_like(frame)
        colours[:] = (255, 196, 0)
        overlay = (colours, area)
        return Result(paint(frame, overlay), area, len(bottoms), offset_pct, overlay)


def process_video(data, suffix, detector, every=2, on_progress=None):
    """Annotate a video. Returns (video bytes, rows, plays_in_browser)."""
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "input" + suffix)
        raw = os.path.join(folder, "raw.mp4")
        final = os.path.join(folder, "final.mp4")
        with open(source, "wb") as f:
            f.write(data)

        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise ValueError("This video could not be opened. Try an MP4 file.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        writer, result, rows, index = None, None, [], 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise ValueError("OpenCV could not create the output video.")
                if index % every == 0:
                    result = detector.detect(frame)
                    rows.append({"time_s": round(index / fps, 3), "lanes": result.lanes,
                                 "offset_pct": result.offset_pct})
                    shown = result.image
                else:
                    shown = paint(frame, result.overlay)  # current frame, latest lanes
                writer.write(cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
                index += 1
                if on_progress:
                    on_progress(index, total)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if index == 0:
            raise ValueError("This video has no readable frames. Try an MP4 file.")

        playable = False
        if shutil.which("ffmpeg"):
            done = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
                 "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                 "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", final],
                capture_output=True)
            playable = done.returncode == 0
        with open(final if playable else raw, "rb") as f:
            return f.read(), rows, playable
