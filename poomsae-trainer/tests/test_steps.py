# Tests for measuring every step and grading it against the elites, on made-up data.
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from measure_steps import end_pose
from summarise_steps import trusted_rows, step_ranges, grade_step


def test_end_pose_of_someone_standing_straight():
    # upright, arms hanging straight down, feet 30 pixels apart, torso 50 long
    f = np.zeros((33, 3))
    f[11, :2], f[12, :2] = [0, 0], [20, 0]          # shoulders
    f[13, :2], f[14, :2] = [0, 25], [20, 25]        # elbows
    f[15, :2], f[16, :2] = [0, 50], [20, 50]        # wrists
    f[23, :2], f[24, :2] = [0, 50], [20, 50]        # hips
    f[25, :2], f[26, :2] = [0, 75], [20, 75]        # knees
    f[27, :2], f[28, :2] = [-5, 100], [25, 100]     # ankles
    pose = end_pose(np.repeat(f[None], 20, axis=0), end=19, fps=60)
    assert pose["left_elbow"] == pytest.approx(180, abs=0.1)
    assert pose["left_shoulder"] == pytest.approx(0, abs=0.1)     # arm along the body
    assert pose["trunk_lean"] == pytest.approx(0, abs=0.1)
    assert pose["stance"] == pytest.approx(30 / 50)
    assert pose["left_knee"] == pytest.approx(180 - np.degrees(np.arctan(5 / 25)), abs=0.1)   # ankle 5 out to the side


def row(clip, athlete, step, end, **m):
    r = {"clip": clip, "athlete": athlete, "step": step, "name": "back stance", "end_s": end, "duration_s": 1.0}
    r.update({k: 150.0 for k in ("left_knee", "right_knee", "left_hip", "right_hip", "left_elbow", "right_elbow",
                                 "left_shoulder", "right_shoulder")})
    r.update({"trunk_lean": 2.0, "stance": 1.0})
    r.update(m)
    return r


def test_a_team_counts_when_it_agrees_and_one_outlier_is_dropped():
    rows = [row("team", 1, 1, 5.0), row("team", 2, 1, 5.1), row("team", 3, 1, 9.0),   # athlete 3 found it wrong
            row("pair", 1, 1, 4.0), row("pair", 2, 1, 4.1),
            row("team", 1, 2, 6.0), row("team", 2, 2, 6.1), row("team", 3, 2, 6.0),
            row("pair", 1, 2, 5.0), row("pair", 2, 2, 5.9),                              # the pair disagrees
            row("solo", 1, 2, 7.0)]
    good = trusted_rows(rows)
    assert len(good[1]) == 4
    assert sorted(r["clip"] for r in good[2]) == ["solo", "team", "team", "team"]      # only the pair is left out


def test_a_squeezed_step_is_left_out():
    rows = [row("solo", 1, 1, 5.0), row("solo", 1, 2, 5.1, duration_s=0.1)]
    assert list(trusted_rows(rows)) == [1]


def test_steps_checked_and_found_wrong_are_left_out():
    rows = [row("solo", 1, 1, 5.0), row("solo", 1, 2, 6.0)]
    assert list(trusted_rows(rows, {"solo": {"bad_steps": [2]}})) == [1]


def test_angles_only_from_front_clips_but_timing_from_all():
    clips = {"a": {"camera": "front"}, "b": {"camera": "front"}, "c": {"camera": "corner"}, "d": {"camera": "corner"}}
    rows = [row(c, 1, s, 5.0 + s) for c in "abcd" for s in (1, 2)]
    ranges = step_ranges(rows, clips)[2]
    assert "duration_s" in ranges                    # four athletes for timing
    assert "left_knee" not in ranges                 # only two front clips for angles


def test_two_clips_of_one_athlete_count_once():
    clips = {"front": {"camera": "front"}, "rear": {"camera": "rear", "same_athlete_as": "front"},
             "other": {"camera": "front"}}
    rows = [row(c, 1, 1, 5.0) for c in clips]
    assert step_ranges(rows, clips)[1] == {}                 # two athletes, not three
    rows.append(row("third", 1, 1, 5.0))
    assert "left_knee" in step_ranges(rows, clips)[1]


def test_arm_angles_left_out_when_the_camera_sees_the_back():
    clips = {"f1": {"camera": "front"}, "f2": {"camera": "front"}, "r1": {"camera": "rear"}, "r2": {"camera": "rear"}}
    rows = [row(c, 1, s, 5.0 + s) for c in clips for s in (1, 2)]
    ranges = step_ranges(rows, clips, from_behind=[2])
    assert "left_elbow" not in ranges[1]                     # rear clips see the back on step 1: only two front clips
    assert "left_elbow" not in ranges[2]                     # front clips see the back on step 2: only two rear clips
    assert "left_knee" in ranges[1] and "left_knee" in ranges[2]    # legs show from both sides



def test_the_most_extreme_values_are_trimmed():
    rows = [row(f"s{i}", 1, 1, 5.0, left_knee=k) for i, k in enumerate([90, 130, 132, 134, 136, 138])]
    n, low, med, high, agree = step_ranges(rows)[1]["left_knee"]
    assert (n, low, high, agree) == (4, 130, 136, True)      # 90 was a wrong label and does not count


def test_only_measurements_the_elites_agree_on_become_rules():
    rows = [row("pair", 1, 1, 4.0, left_knee=130, left_elbow=20), row("pair", 2, 1, 4.0, left_knee=135, left_elbow=170),
            row("solo", 1, 1, 4.0, left_knee=140, left_elbow=90)]
    ranges = step_ranges(rows)[1]
    assert ranges["left_knee"][4] is True             # 130 to 140, they agree
    assert ranges["left_elbow"][4] is False           # 20 to 170, not a defined part of this step


def test_grade_step_perfect_good_and_margin():
    ranges = {"left_knee": (6, 130, 135, 140, True), "left_elbow": (6, 20, 90, 170, False)}
    assert grade_step({"left_knee": 142, "left_elbow": 5}, ranges) == ("PERFECT", [])   # within the 5 deg margin
    grade, notes = grade_step({"left_knee": 150}, ranges)
    assert grade == "GOOD" and notes == ["left knee 150 deg (elite 130-140)"]
    assert grade_step({"left_knee": 150}, {"left_elbow": (6, 20, 90, 170, False)}) == (None, [])


def test_mirrored_step_gets_the_other_sides_ranges_with_left_and_right_swapped():
    from summarise_steps import with_mirrors
    ranges = {20: {"right_hip": (5, 145, 150, 159, True), "trunk_lean": (5, 0, 1, 4, True)}}
    filled = with_mirrors(ranges, [[20, 26]])
    assert filled[26] == {"left_hip": (5, 145, 150, 159, True), "trunk_lean": (5, 0, 1, 4, True)}
    assert with_mirrors({20: {}, 26: {"x": 1}}, [[20, 26]])[26] == {"x": 1}     # trusted steps keep their own


def test_judge_step_kta_miss_beats_elite_grade():
    from summarise_steps import judge_step
    ranges = {"left_knee": (6, 130, 135, 140, True)}
    passed = [{"what": "a", "passed": True, "deduction": 0.1}]
    failed = [{"check": "hand_at_solar_plexus", "what": "target punch at solar plexus height", "passed": False, "deduction": 0.1}]
    assert judge_step(failed, ranges, {"left_knee": 135}) == ("MISS", ["target punch at solar plexus height (-0.1)"], 0.1)
    assert judge_step(passed, ranges, {"left_knee": 147})[0] == "GOOD"
    # far outside the elite range is presentation, not an accuracy mistake: no deduction
    assert judge_step(passed, ranges, {"left_knee": 160}) == ("GOOD", ["left knee 160 deg (elite 130-140)"], 0.0)
    assert judge_step(passed, {}, {}) == ("PERFECT", [], 0.0)        # only KTA checks, all passed
    assert judge_step([], {}, {}) == (None, [], 0.0)                 # nothing judges this step


def test_slow_timing_is_never_an_accuracy_deduction():
    from summarise_steps import judge_step
    ranges = {"duration_s": (6, 0.4, 0.45, 0.5, True)}
    assert judge_step([], ranges, {"duration_s": 1.5}) == ("GOOD", ["time 1.50 s (elite 0.40-0.50)"], 0.0)


def test_one_deduction_for_each_wrong_part_of_a_step():
    from summarise_steps import judge_step
    high = {"check": "hand_at_solar_plexus", "what": "a", "passed": False, "deduction": 0.1}
    bent = {"check": "arm_straight", "what": "b", "passed": False, "deduction": 0.1}
    toes = {"check": "toes_forward_in_horse_stance", "what": "c", "passed": False, "deduction": 0.1}
    assert judge_step([high, bent], {}, {}) == ("MISS", ["a", "b (-0.1)"], 0.1)          # one punch, one mistake
    assert judge_step([high, toes], {}, {}) == ("MISS", ["a (-0.1)", "c (-0.1)"], 0.2)   # punch and stance: 0.2
    kihap = {"check": "kihap", "what": "d", "passed": False, "deduction": 0.3}
    assert judge_step([high, kihap], {}, {})[2] == 0.4                                  # major mistake on top

def test_ghost_limb_is_drawn_at_the_elite_angle():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "replay"))
    from PIL import Image
    from ghost import ghosts_for_step, draw_ghost, angle
    ranges = {"right_knee": (6, 155, 160, 173, True)}
    g = ghosts_for_step([], ranges, {"right_knee": 127})
    assert g == [{"kind": "angle", "measure": "right_knee", "target": 155}]     # nearest edge of the range
    p = np.zeros((33, 2))
    p[[11, 12], :] = [[90, 0], [110, 0]]; p[[23, 24], :] = [[90, 100], [110, 100]]
    p[26] = [110, 200]                                       # right knee straight below the hip
    p[28] = [110 + 100 * np.sin(np.radians(53)), 200 + 100 * np.cos(np.radians(53))]   # knee at 127 deg
    assert angle(p, 24, 26, 28) == pytest.approx(127, abs=0.5)
    img = Image.new("RGBA", (400, 400))
    draw_ghost(img, p, g[0])                                 # draws without error, inside the picture
    assert np.array(img)[..., 3].max() > 0


def test_a_failed_hand_height_gets_a_height_ghost():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "replay"))
    from ghost import ghosts_for_step
    kta = [{"check": "hand_at_solar_plexus", "side": "right", "passed": False, "what": "x", "deduction": 0.1}]
    assert ghosts_for_step(kta, {}, {}) == [{"kind": "height", "check": "hand_at_solar_plexus", "side": "right"}]


def test_presentation_pointers_no_number():
    from presentation import pointers
    elite = {m: (0.0, 1.0, 2.0) for m in ("peak_at", "peak_speed", "variation", "in_range", "stop_s", "lean")}
    mine = {m: 1.0 for m in elite}
    mine["variation"] = 0.2                               # flat rhythm: well below the elite median
    mine["stop_s"] = 1.8                                  # slow to stop, but filmed at 30 fps
    out = pointers(mine, elite, fps=30)
    assert any("flatter" in p for p in out["rhythm and tempo"]["work on"])
    assert not any("stop" in p for p in out["rhythm and tempo"]["work on"])     # skipped below 50 fps
    assert "upright posture" in out["expression of energy"]["good"]
    assert any("stop" in p for p in pointers(mine, elite, fps=60)["rhythm and tempo"]["work on"])
