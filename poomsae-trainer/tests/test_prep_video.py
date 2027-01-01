# Tests for the video checks. They use plain numbers, so no video is needed.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from prep_video import video_warnings, target_size


def test_60fps_1080p_is_fine():
    assert video_warnings(60, 1080, 1920, 3600) == []


def test_phone_59_96_fps_is_fine():
    # my full Koryo video is 59.96 fps, which should not warn
    assert video_warnings(59.96, 1080, 1920, 3730) == []


def test_30fps_is_fine_and_15fps_warns():
    assert video_warnings(29.97, 1080, 1920, 900) == []
    warnings = video_warnings(15, 1080, 1920, 450)
    assert len(warnings) == 1 and "below 30" in warnings[0]


def test_4k_warns_and_shrinks_to_1080p():
    # my full Koryo video is 4K portrait
    warnings = video_warnings(59.96, 2160, 3840, 3730)
    assert len(warnings) == 1 and "bigger than 1080p" in warnings[0]
    assert target_size(2160, 3840) == (1080, 1920)
    assert target_size(3840, 2160) == (1920, 1080)


def test_small_video_keeps_its_size():
    assert target_size(608, 1080) == (608, 1080)


def test_empty_file_is_an_error():
    assert "no frames" in video_warnings(0, 0, 0, 0)[0]


def test_video_split_into_pieces_that_start_on_analysed_frames():
    from extract_mediapipe import pieces
    p = pieces(3752, step=2, parts=4)
    assert len(p) == 4 and p[0][0] == 0 and p[-1][1] == 3752
    assert all(a % 2 == 0 for a, b in p)                       # every piece starts on a frame step 2 analyses
    assert all(p[k][1] == p[k + 1][0] for k in range(3))       # no gaps, no overlaps
