from pathlib import Path

import cv2
import numpy as np
import pytest
from inference.engine import ClassicDetector, UNetDetector, process_video
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = sorted((ROOT / "data" / "sample_test_images").glob("*.jpg"))


@pytest.fixture(scope="module")
def unet():
    return UNetDetector(str(ROOT / "models" / "best_model_v2_safe.pth"))


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_unet_finds_the_cars_own_lane(unet, path):
    photo = np.array(Image.open(path).convert("RGB"))
    result = unet.detect(photo)
    assert result.image.shape == photo.shape
    assert 3 <= result.lanes <= 6
    assert abs(result.offset_pct) < 8  # every sample was taken from inside a lane


def test_a_blank_photo_has_no_lanes():
    result = ClassicDetector().detect(np.full((360, 640, 3), 90, np.uint8))
    assert result.lanes == 0 and result.offset_pct is None


def test_video_keeps_every_frame(tmp_path):
    source = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for _ in range(7):
        writer.write(np.full((180, 320, 3), 80, np.uint8))
    writer.release()
    video, rows, _ = process_video(source.read_bytes(), ".mp4", ClassicDetector(), every=3)
    assert [row["time_s"] for row in rows] == [0, 0.3, 0.6]
    target = tmp_path / "out.mp4"
    target.write_bytes(video)
    assert int(cv2.VideoCapture(str(target)).get(cv2.CAP_PROP_FRAME_COUNT)) == 7


def test_a_file_that_is_not_a_video_is_refused():
    with pytest.raises(ValueError, match="could not be opened|no readable frames"):
        process_video(b"not a video", ".mp4", ClassicDetector())
