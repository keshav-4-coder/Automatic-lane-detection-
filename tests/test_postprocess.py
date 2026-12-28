import cv2
import numpy as np
import pytest
from inference.postprocess import compute_lane_offset, draw_lanes, find_lanes

W, H = 256, 512


def road(*lines, thickness=5):
    mask = np.zeros((H, W), np.uint8)
    for start, end in lines:
        cv2.line(mask, start, end, 1, thickness)
    return mask


def test_two_lines_give_the_position():
    lanes = find_lanes(road(((120, 200), (40, 511)), ((136, 200), (200, 511))))
    assert len(lanes) == 2
    assert lanes[0].x(511) == pytest.approx(40, abs=2)
    # The lane runs from 40 to 200, so its middle is 120 and the camera at 128 is 8 px to the right.
    assert compute_lane_offset(lanes, W, H) == pytest.approx(8, abs=2)


def test_lines_that_meet_at_the_horizon_stay_separate_and_straight():
    lanes = find_lanes(road(((128, 180), (30, 511)), ((128, 180), (226, 511)), ((128, 180), (0, 330))))
    assert len(lanes) == 3
    for x_bottom, lane in ((30, lanes[1]), (226, lanes[2])):
        middle = (128 + x_bottom) / 2
        assert float(lane.x(345)) == pytest.approx(middle, abs=3)


def test_specks_are_ignored_and_one_line_gives_no_position():
    mask = road(((100, 200), (40, 511)))
    mask[300:310, 200:206] = 1
    lanes = find_lanes(mask)
    assert len(lanes) == 1
    assert compute_lane_offset(lanes, W, H) is None
    assert find_lanes(np.zeros((H, W))) == []


def test_a_short_gap_does_not_split_a_line():
    mask = road(((100, 200), (40, 511)))
    mask[350:358] = 0
    assert len(find_lanes(mask)) == 1


def test_drawing_scales_to_the_photo_and_keeps_the_original():
    photo = np.zeros((720, 1280, 3), np.uint8)
    lanes = find_lanes(road(((120, 200), (40, 511))))
    drawn = draw_lanes(photo, lanes, (W, H))
    assert photo.max() == 0
    assert drawn.shape == photo.shape
    assert drawn[700, :, 0].argmax() == pytest.approx(43 * 5, abs=20)
