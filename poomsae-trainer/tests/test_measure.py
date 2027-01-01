# Tests for the double side kick measurements. Run from the repo folder with: pytest
# Each test uses made-up data where I know the right answer, so no video is needed.
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from measure import (joint_angle, leg_signals, find_kicks, find_double_kick, hold_time, kick_timing,
                     track_people, label_movements, body_speed, landing, find_single_kick, slow_stretch)
from audio import loudest
from check_rules import check_kick, grade_kick

RULES = {"judged_kick": 2, "knee_lockout_deg": 165, "hold_s": 0.3, "min_height": None}


def test_straight_leg_is_180():
    hip, knee, ankle = np.array([[0, 0]]), np.array([[0, 1]]), np.array([[0, 2]])
    assert joint_angle(hip, knee, ankle)[0] == pytest.approx(180, abs=0.1)


def test_right_angle_is_90():
    hip, knee, ankle = np.array([[0, 0]]), np.array([[0, 1]]), np.array([[1, 1]])
    assert joint_angle(hip, knee, ankle)[0] == pytest.approx(90, abs=0.1)


def test_standing_still_has_no_lift():
    # one person standing straight, both feet on the floor
    frame = np.zeros((33, 3))
    frame[11, :2], frame[12, :2] = [0, 0], [10, 0]       # shoulders
    frame[23, :2], frame[24, :2] = [0, 50], [10, 50]     # hips
    frame[25, :2], frame[26, :2] = [0, 75], [10, 75]     # knees
    frame[27, :2], frame[28, :2] = [0, 100], [10, 100]   # ankles
    lm = np.repeat(frame[None], 5, axis=0)
    knee, lift = leg_signals(lm, "right")
    assert knee == pytest.approx(180, abs=0.1)
    assert lift == pytest.approx(0, abs=0.01)


def test_hold_time_30_frames_at_60fps():
    knee = np.full(60, 100.0)
    lift = np.zeros(60)
    knee[10:40] = 170       # locked out for 30 frames
    lift[10:40] = 1.0
    assert hold_time(knee, lift, peak=20, dt=1 / 60) == pytest.approx(0.5)


def test_no_hold_if_knee_not_locked():
    knee = np.full(60, 158.0)
    lift = np.ones(60)
    assert hold_time(knee, lift, peak=20, dt=1 / 60) == 0


def bump(t, centre, height, width):
    return height * np.exp(-((t - centre) / width) ** 2)


def make_double_kick(setup_lift=0.5):
    """Knee angle and lift for a double side kick at 60 fps: setup kick at 0.6 s, high kick at 1.0 s."""
    t = np.arange(0, 2, 1 / 60)
    knee = 90 + bump(t, 0.6, 60, 0.06) + bump(t, 1.0, 85, 0.08)    # peaks near 150 and 175 deg
    lift = bump(t, 0.6, setup_lift, 0.1) + bump(t, 1.0, 2.5, 0.12)
    return t, knee, lift


def test_finds_both_kicks_with_timestamps():
    t, knee, lift = make_double_kick()
    kicks = find_kicks(knee, t)
    assert len(kicks) == 2
    assert t[kicks[0]["peak"]] == pytest.approx(0.6, abs=1 / 60)
    assert t[kicks[1]["peak"]] == pytest.approx(1.0, abs=1 / 60)
    for k in kicks:
        assert k["start"] < k["peak"] < k["end"]


def test_rechamber_splits_the_two_kicks():
    # the setup kick ends where the high kick starts, at the most bent knee between them
    t, knee, lift = make_double_kick()
    setup, high = find_double_kick(find_kicks(knee, t), lift, t)
    assert setup["end"] == high["start"]
    assert knee[setup["end"]] < 100


def test_wobble_during_hold_is_not_a_second_kick():
    # found on my left kick: the knee went 179, 173, 176 deg while holding, and was counted twice
    t = np.arange(0, 2, 1 / 60)
    knee = 90 + bump(t, 1.0, 88, 0.15) - bump(t, 1.05, 4, 0.02)
    kicks = find_kicks(knee, t)
    assert len(kicks) == 1


def test_setup_kick_near_the_floor_still_counts():
    # found on my left kick: the setup kick barely lifts the foot, but it is still the first kick
    t, knee, lift = make_double_kick(setup_lift=0.0)
    pair = find_double_kick(find_kicks(knee, t), lift, t)
    assert pair is not None
    assert t[pair[0]["peak"]] == pytest.approx(0.6, abs=1 / 60)


def test_kicks_far_apart_are_not_a_double_kick():
    t = np.arange(0, 4, 1 / 60)
    knee = 90 + bump(t, 0.6, 80, 0.06) + bump(t, 3.0, 80, 0.06)
    lift = bump(t, 0.6, 1.0, 0.1) + bump(t, 3.0, 2.0, 0.1)
    assert find_double_kick(find_kicks(knee, t), lift, t) is None


def test_rule_check_pass_and_fail():
    good = check_kick(knee_deg=171, hold_s=0.4, height=1.0, rules=RULES)
    bad = check_kick(knee_deg=158, hold_s=0.2, height=1.0, rules=RULES)
    assert [r[3] for r in good] == ["PASS", "PASS", "not set yet"]
    assert [r[3] for r in bad] == ["FAIL", "FAIL", "not set yet"]


def test_timing_of_a_double_kick():
    # setup kick at 0.6 s, high kick peaks at 1.0 s. The knee passes 165 deg about 0.03 s before
    # the peak, so the high kick locks out about 0.37 s after the setup kick
    t, knee, lift = make_double_kick()
    setup, high = find_double_kick(find_kicks(knee, t), lift, t)
    timing = kick_timing(knee, lift, t, setup, high)
    assert timing["gap_s"] == pytest.approx(0.37, abs=2 / 60)
    assert timing["high_lock_s"] <= timing["high_peak_s"]
    assert timing["rechamber_deg"] < 100
    assert 0 < timing["rechamber_pause_s"] < timing["gap_s"]
    assert 0 < timing["extend_s"] < timing["gap_s"]
    assert timing["extend_speed_dps"] > 0
    assert timing["hold_s"] > 0


def test_longer_rechamber_pause_is_measured():
    # knee held bent at 90 deg for 0.3 s between the kicks
    t = np.arange(0, 2, 1 / 60)
    knee = np.full(len(t), 90.0)
    knee[:30] = 90 + bump(t[:30], 0.3, 60, 0.06)           # setup kick at 0.3 s
    knee[48:] = 90 + bump(t[48:], 1.1, 85, 0.1)            # high kick at 1.1 s
    lift = bump(t, 0.3, 0.5, 0.1) + bump(t, 1.1, 2.5, 0.15)
    setup, high = find_double_kick(find_kicks(knee, t), lift, t)
    assert kick_timing(knee, lift, t, setup, high)["rechamber_pause_s"] > 0.3


def make_people(xs):
    """Frames of people standing at the given hip x positions (nan = not found)."""
    people = np.full((len(xs), len(xs[0]), 33, 3), np.nan)
    for f, row in enumerate(xs):
        for p, x in enumerate(row):
            if not np.isnan(x):
                people[f, p, :, 0] = x
                people[f, p, :, 1] = 0
    return people


def test_athletes_keep_their_slot_when_mediapipe_swaps_them():
    # three athletes at x = 100, 200, 300. MediaPipe lists them in a different order each frame,
    # and loses the middle one in frame 2
    nan = np.nan
    people = make_people([[300, 100, 200], [100, 200, 300], [305, nan, 105], [210, 110, 310]])
    hip_x = track_people(people)[:, :, 23, 0]
    assert hip_x[0].tolist() == [100, 200, 300]
    assert hip_x[1].tolist() == [100, 200, 300]
    assert hip_x[2, 0] == 105 and np.isnan(hip_x[2, 1]) and hip_x[2, 2] == 305
    assert hip_x[3].tolist() == [110, 210, 310]


def test_movements_split_at_the_pauses():
    # body speed is 1 while moving, with pauses (dipping to 0.1) at frames 10, 50, 150, 220 and 280.
    # The two kicks are found from the knee at frames 60-90 and 300-330. Each movement ends at its
    # pause, so each kick's step starts at the pause just before it (50 and 280)
    t = np.arange(400) / 60
    speed = np.ones(400)
    for dip in (10, 50, 150, 220, 280):
        speed[dip - 3:dip + 4] = 0.1 + 0.05 * np.abs(np.arange(-3, 4))   # V-shaped, lowest at the dip
    speed[118:123] = 0.6        # a small slow-down inside a movement, not a pause
    speed[149] = speed[151] = 0.1   # ripples inside one pause should not count as two pauses
    sequence = ["a", "kick 1", "b", "c", "d", "kick 2"]
    steps = label_movements(speed, t, sequence, {1: (60, 90), 5: (300, 330)})
    assert steps == [("a", 10, 50), ("kick 1", 50, 90), ("b", 90, 150), ("c", 150, 220),
                     ("d", 220, 280), ("kick 2", 280, 330)]


def test_landing_is_when_the_foot_is_back_down():
    lift = np.array([0, 0, 1, 2, 3, 2, 1, 0.5, 0.1, 0])
    assert landing(lift, after=4) == 8


def test_body_speed_is_zero_standing_still_and_positive_moving():
    frame = np.zeros((33, 3))
    frame[11, :2], frame[12, :2] = [0, 0], [10, 0]       # shoulders
    frame[23, :2], frame[24, :2] = [0, 50], [10, 50]     # hips, so the torso is 50 long
    still = np.repeat(frame[None], 30, axis=0)
    t = np.arange(30) / 60
    assert body_speed(still, t) == pytest.approx(0, abs=1e-9)
    moving = still.copy()
    moving[:, 15, 0] = np.arange(30) * 5                 # one wrist moves 5 pixels a frame
    assert body_speed(moving, t)[15] > 0


ELITE = {"knee_deg": (10, 174, 178, 179), "height": (10, 3.1, 3.4, 5.1), "hold_s": (10, 0.17, 0.3, 0.4),
         "gap_s": (9, 0.27, 0.3, 0.4), "rechamber_deg": (9, 47, 78, 97)}
GRADE_RULES = dict(RULES, elite_compare={"knee_deg": "low", "height": "low", "hold_s": "low",
                                         "gap_s": "both", "rechamber_deg": "high"})


def kick(**changes):
    timing = {"knee_deg": 178, "height": 3.5, "hold_s": 0.35, "gap_s": 0.3, "rechamber_deg": 80}
    timing.update(changes)
    return timing


def test_grade_perfect_inside_elite_range():
    assert grade_kick(kick(), GRADE_RULES, ELITE) == ("PERFECT", [])


def test_grade_better_than_elite_is_still_perfect():
    # a straighter knee or a longer hold than every elite kick is not a fault
    assert grade_kick(kick(knee_deg=180, hold_s=0.5), GRADE_RULES, ELITE)[0] == "PERFECT"


def test_grade_good_outside_elite_range_says_why():
    grade, notes = grade_kick(kick(rechamber_deg=111, gap_s=0.23), GRADE_RULES, ELITE)
    assert grade == "GOOD"
    assert notes == ["rhythm gap 0.23 s (elite 0.27-0.40)", "rechamber 111 deg (elite 47-97)"]


def test_grade_miss_when_a_rule_fails():
    grade, notes = grade_kick(kick(hold_s=0.2, rechamber_deg=111), GRADE_RULES, ELITE)
    assert grade == "MISS"
    assert notes == ["hold 0.20 s (rule 0.3+)"]


def test_single_kick_is_the_highest_one_in_the_window():
    # three knee peaks on one leg: a deep stance at 1 s, the kick at 2 s, another stance at 3 s
    t = np.arange(0, 4, 1 / 60)
    knee = 90 + bump(t, 1.0, 85, 0.1) + bump(t, 2.0, 85, 0.1) + bump(t, 3.0, 85, 0.1)
    lift = bump(t, 1.0, 1.4, 0.1) + bump(t, 2.0, 3.0, 0.1) + bump(t, 3.0, 1.2, 0.1)
    kick = find_single_kick(knee, lift, t, 0, len(t) - 1)
    assert t[kick["peak"]] == pytest.approx(2.0, abs=1 / 60)
    assert find_single_kick(knee, lift, t, 0, 30) is None


def test_slow_stretch_finds_the_long_slow_movement():
    # moving fast for most of 20 s, slow for 6 s (like the 8-count strike), and a short 1 s pause
    t = np.arange(0, 20, 1 / 60)
    speed = np.full(len(t), 2.0)
    speed[120:480] = 0.4
    speed[600:660] = 0.1
    s, e = slow_stretch(speed, t, 0, len(t) - 1)
    assert t[s] == pytest.approx(2.0, abs=0.3) and t[e] == pytest.approx(8.0, abs=0.3)
    assert slow_stretch(speed, t, 500, len(t) - 1) is None


def test_kihap_is_the_loudest_sound():
    db = np.full(400, 55.0)          # 20 s of background sound, every 0.05 s
    db[100] = 77                     # kihap at 5 s
    db[300] = 62                     # a louder step at 15 s, not a kihap
    assert loudest(db, 0, 10) == pytest.approx(5.0)
    assert loudest(db, 10, 20) is None


def test_kick_step_starts_at_the_last_real_stop_not_a_dip_in_the_cross_step():
    # a real stop at frame 50 (the punch), then a shallow dip at 80 (the cross step), kick from 100
    t = np.arange(300) / 60
    speed = np.full(300, 2.0)
    speed[47:54] = 0.2 + 0.1 * np.abs(np.arange(-3, 4))
    speed[77:84] = 1.0 + 0.1 * np.abs(np.arange(-3, 4))
    steps = label_movements(speed, t, ["punch", "side kick"], {1: (100, 150)})
    assert steps[1] == ("side kick", 50, 150)


def test_anchors_next_to_each_other_share_a_boundary():
    # a kihap step (found from the sound) straight after a kick: it starts where the kick lands
    t = np.arange(300) / 60
    speed = np.full(300, 2.0)
    steps = label_movements(speed, t, ["kick", "strike, kihap"], {0: (20, 100), 1: (130, 160)})
    assert steps[1] == ("strike, kihap", 100, 160)


def test_camera_zoom_is_not_movement():
    # standing still while the camera zooms in by 50% over half a second
    frame = np.zeros((33, 3))
    frame[11, :2], frame[12, :2] = [0, 0], [10, 0]
    frame[23, :2], frame[24, :2] = [0, 50], [10, 50]
    frame[25, :2], frame[26, :2] = [0, 75], [10, 75]
    frame[27, :2], frame[28, :2] = [0, 100], [10, 100]
    frame[13:17, :2] = [[-5, 25], [15, 25], [-5, 45], [15, 45]]
    zoom = np.concatenate([np.ones(30), np.linspace(1, 1.5, 30), np.full(30, 1.5)])
    lm = np.repeat(frame[None], 90, axis=0)
    lm[:, :, :2] = (lm[:, :, :2] + 200) * zoom[:, None, None]    # zoom about a point away from me
    # the torso length is smoothed over 0.5 s, so a little is left while zooming. A real stop is under 0.5
    assert body_speed(lm, np.arange(90) / 60).max() < 0.25


def test_step_found_from_a_sound_only_fixes_its_end():
    # a kick ends at 100. The next step ends with a snap at 250. The step between ends at the
    # deepest pause (160), and the snap step starts there
    t = np.arange(300) / 60
    speed = np.ones(300)
    for dip, depth in ((130, 0.6), (160, 0.1)):
        speed[dip - 3:dip + 4] = depth + 0.05 * np.abs(np.arange(-3, 4))
    steps = label_movements(speed, t, ["kick", "step", "snap step"], {0: (20, 100), 2: (None, 250)})
    assert steps[1:] == [("step", 100, 160), ("snap step", 160, 250)]


def test_follow_athlete_ignores_the_crowd():
    from measure import follow_athlete
    frames = 100
    people = np.full((frames, 2, 33, 3), np.nan)
    def person(x, feet_y):
        p = np.zeros((33, 3))
        p[:, 0] = x
        p[[11, 12], 1] = feet_y - 300      # shoulders
        p[[23, 24], 1] = feet_y - 150      # hips: torso length 150
        p[[27, 28], 1] = feet_y            # ankles
        return p
    for f in range(frames):
        athlete = person(400 + 3 * f, 900)          # walks across the mat
        spectator = person(700, 600)                # stands behind the rope
        a, s = (0, 1) if f % 7 else (1, 0)          # MediaPipe swaps their order now and then
        people[f, a], people[f, s] = athlete, spectator
    people[40:45, :] = np.nan                       # athlete missed for a few frames
    people[40:45, 0] = person(700, 600)             # only the spectator is found
    lm = follow_athlete(people, start=10)
    assert np.allclose(lm[:40, 27, 1], 900) and np.allclose(lm[45:, 27, 1], 900)
    assert np.isnan(lm[40:45, 0, 0]).all()          # the spectator is never taken instead
    people[10] = np.nan                             # nobody found at the start frame
    assert np.allclose(follow_athlete(people, start=10)[:40, 27, 1][~np.isnan(people[:40, 0, 27, 1])], 900)
