# Tests for the landmark clean-up, on made-up data where I know the right answer.
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from clean import fix_swaps, remove_spikes, fill_short_gaps, LEGS


def standing(frames=20):
    """One person standing still: left leg at x = 0, right leg at x = 40, torso 50 long."""
    f = np.zeros((33, 3))
    f[:, 2] = 1
    f[11, :2], f[12, :2] = [0, 0], [40, 0]
    for (l, r), y in zip(zip(*LEGS), (50, 75, 100, 105, 110)):
        f[l, :2], f[r, :2] = [0, y], [40, y]
    return np.repeat(f[None], frames, axis=0)


def test_one_frame_leg_swap_is_undone():
    lm = standing()
    left, right = LEGS
    lm[8, left + right] = lm[8, right + left]       # MediaPipe swaps the legs in frame 8
    fixed, n = fix_swaps(lm, left, right, fps=60)
    assert n == 1
    assert np.allclose(fixed, standing())


def test_legs_passing_each_other_are_not_swapped():
    # walking: the left leg moves from x = 0 to x = 40 and the right leg the other way, a little each frame
    lm = standing(41)
    left, right = LEGS
    for f in range(41):
        lm[f, left, 0], lm[f, right, 0] = f, 40 - f
    fixed, n = fix_swaps(lm, left, right, fps=60)
    assert n == 0


def test_long_whole_body_flip_is_undone():
    # found on my full Koryo: MediaPipe decided I faced the other way for 14 frames (8.59 to 8.81 s)
    # while turning into back stance, then corrected itself
    lm = standing(60)
    left, right = LEGS
    lm[20:34, left + right] = lm[20:34, right + left]
    fixed, n = fix_swaps(lm, left, right, fps=60)
    assert n == 14
    assert np.allclose(fixed, standing(60))


def test_swapped_from_the_start_follows_mediapipe_after_it_corrects_itself():
    # if MediaPipe is wrong for the first 5 frames and right for the next 55, trust the 55
    lm = standing(60)
    left, right = LEGS
    lm[:5, left + right] = lm[:5, right + left]
    fixed, _ = fix_swaps(lm, left, right, fps=60)
    assert np.allclose(fixed, standing(60))


def test_spikes_of_one_and_two_frames_are_removed():
    lm = standing()
    lm[5, 27, :2] = [300, 300]                      # ankle jumps away for one frame
    lm[12:14, 25, :2] = [200, 0]                    # knee jumps away for two frames
    cleaned, n = remove_spikes(lm)
    assert n == 3
    assert np.isnan(cleaned[5, 27, 0]) and np.isnan(cleaned[12:14, 25, 0]).all()
    assert not np.isnan(cleaned[11, 25, 0]) and not np.isnan(cleaned[14, 25, 0])


def test_a_fast_kick_is_not_a_spike():
    # the right foot goes up 3 torso lengths and back in 0.3 s at 30 fps
    lm = standing(30)
    up = 150 * np.sin(np.linspace(0, np.pi, 9))
    lm[10:19, 28, 1] -= up
    _, n = remove_spikes(lm)
    assert n == 0


def test_short_gaps_are_filled_and_long_gaps_are_not():
    lm = standing(40).astype(float)
    lm[:, 27, 0] = np.arange(40)
    lm[5:8, 27, 0] = np.nan                          # 3 frames missing
    lm[20:35, 27, 0] = np.nan                        # 15 frames missing
    filled = fill_short_gaps(lm, max_frames=5)
    assert np.allclose(filled[5:8, 27, 0], [5, 6, 7])
    assert np.isnan(filled[20:35, 27, 0]).all()
