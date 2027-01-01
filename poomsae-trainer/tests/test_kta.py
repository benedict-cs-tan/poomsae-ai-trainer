# Tests for the KTA checks, on made-up poses where I know the right answer.
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from kta import toes_forward_in_horse_stance, hand_at_solar_plexus, hand_at_neck_or_philtrum, back_to_camera, not_judged, forward_stance_back_knee_straight, horse_stance_upright, run_kta


def pose(frames=10):
    """Standing upright facing the camera: shoulders at y = 0, hips at y = 100 (torso 100 long)."""
    f = np.zeros((33, 3))
    f[0, :2] = [50, -40]                              # nose
    f[11, :2], f[12, :2] = [70, 0], [30, 0]           # shoulders
    f[23, :2], f[24, :2] = [65, 100], [35, 100]       # hips
    f[25, :2], f[26, :2] = [65, 150], [35, 150]       # knees
    f[27, :2], f[28, :2] = [65, 200], [35, 200]       # ankles
    f[13, :2], f[14, :2] = [80, 50], [20, 50]         # elbows
    f[15, :2], f[16, :2] = [80, 100], [20, 100]       # wrists hanging by the hips
    return np.repeat(f[None], frames, axis=0)


def test_punch_at_solar_plexus_passes_and_at_shoulder_fails():
    times = np.arange(10) / 60
    lm = pose()
    lm[:, 16, :2] = [-60, 35]                         # right fist out at solar plexus height (0.35 down the torso)
    assert hand_at_solar_plexus(lm, times, 0, 9, "right", {})[0]
    lm[:, 16, :2] = [-60, 2]                          # at shoulder height
    assert not hand_at_solar_plexus(lm, times, 0, 9, "right", {})[0]


def test_arc_hand_strike_at_neck_or_philtrum():
    times = np.arange(10) / 60
    lm = pose()
    lm[:, 9, :2], lm[:, 10, :2] = [55, -30], [45, -30]    # mouth corners, so the philtrum is at y = -35
    for y in (-35, -10):                              # philtrum, then neck
        lm[:, 16, :2] = [-60, y]
        assert hand_at_neck_or_philtrum(lm, times, 0, 9, "right", {})[0]
    lm[:, 16, :2] = [-60, -60]                        # up at the forehead
    assert not hand_at_neck_or_philtrum(lm, times, 0, 9, "right", {})[0]


def test_forward_stance_needs_a_straight_back_knee():
    times = np.arange(10) / 60
    lm = pose()
    assert forward_stance_back_knee_straight(lm, times, 0, 9, "any", {})[0]     # both legs straight
    lm[:, 25, :2] = [100, 150]                        # left knee bent out to the side
    lm[:, 26, :2] = [0, 150]                          # right knee bent too
    assert not forward_stance_back_knee_straight(lm, times, 0, 9, "any", {})[0]


def test_horse_stance_upright_and_leaning():
    times = np.arange(10) / 60
    lm = pose()
    assert horse_stance_upright(lm, times, 0, 9, "any", {})[0]
    lm[:, 11:13, 0] += 40                             # shoulders 40 to the side of the hips: about 22 deg lean
    assert not horse_stance_upright(lm, times, 0, 9, "any", {})[0]


def test_checks_needing_the_hands_are_skipped_from_behind():
    times = np.arange(10) / 60
    lm = pose()
    rules = [{"check": "hand_at_solar_plexus", "what": "punch", "page": 55, "steps": {1: "right"}},
             {"check": "horse_stance_upright", "what": "upright", "page": 38, "steps": {1: "any"}}]
    steps = [("target punch", 0, 9)]
    assert [r["check"] for r in run_kta(lm, times, steps, rules)[1]] == ["hand_at_solar_plexus", "horse_stance_upright"]
    assert [r["check"] for r in run_kta(lm, times, steps, rules, from_behind=[1])[1]] == ["horse_stance_upright"]


def test_hands_finishing_long_after_the_stance():
    from transitions import sync_gap
    times = np.arange(60) / 60
    lm = pose(60)
    lm[:20, 27, 0] = np.linspace(20, 65, 20)          # left foot steps in, stance set at frame 20
    lm[:40, 15, 1] = np.linspace(-20, 100, 40)        # left hand still moving until frame 40
    gap = sync_gap(lm, times, 0, 59)
    assert 0.2 < gap < 0.45                           # hands settle about a third of a second later


def test_kihap_heard_missing_and_flat_audio():
    from audio import run_kihaps, STEP_S
    times = np.arange(0, 10, 0.1)
    steps = [("a", 0, 19), ("b", 20, 39), ("c", 40, 59), ("strike, kihap", 60, 79), ("d", 80, 99)]
    db = np.full(int(10 / STEP_S), 40.0)
    db[int(3.0 / STEP_S)] = 50                       # a strike, 10 dB above the room
    loud = db.copy(); loud[int(7.5 / STEP_S)] = 62   # a kihap, 22 dB above
    assert run_kihaps(loud, times, steps)[4][0]["passed"]
    assert not run_kihaps(db, times, steps)[4][0]["passed"]       # no kihap: -0.3
    close = db.copy(); close[int(7.5 / STEP_S)] = 51                # 1 dB above the strike: cannot tell
    assert 4 not in run_kihaps(close, times, steps)
    flat = np.full(int(10 / STEP_S), 40.0); flat[int(3.0 / STEP_S)] = 45
    assert run_kihaps(flat, times, steps) == {}                   # too flat to judge


def test_a_rear_camera_sees_the_back_on_the_other_steps():
    from_behind = [3, 4]                               # a front camera sees the back on steps 3 and 4
    assert back_to_camera(from_behind, 5) == [3, 4]
    assert back_to_camera(from_behind, 5, "rear") == [1, 2, 5]


def test_disclaimer_for_what_could_not_be_judged():
    rules = [{"check": "hand_at_solar_plexus", "steps": {2: "right"}}, {"check": "horse_stance_upright", "steps": {2: "any"}}]
    stance = [{"check": "horse_stance_upright", "passed": True}]
    assert not_judged(2, "punch", rules, stance, hidden=[2]) == "partly judged: hands hidden from this camera"
    assert not_judged(2, "punch", rules, [], hidden=[]) == "not judged: body not seen clearly"
    assert not_judged(3, "step forward", rules, [], hidden=[]) == "not judged: no accuracy check for this move yet"
    both = stance + [{"check": "hand_at_solar_plexus", "passed": False}]
    assert not_judged(2, "punch", rules, both, hidden=[]) is None
    assert not_judged(2, "punch, kihap", rules, both, hidden=[]) == "kihap not judged: too noisy to hear"


def test_toes_forward_in_horse_stance():
    times = np.arange(10) / 60
    lm = pose()                                       # facing the camera, torso 100 long, left foot on the right
    lm[:, 29, :2], lm[:, 31, :2] = [65, 195], [66, 210]     # left heel, left toe: pointing at the camera
    lm[:, 30, :2], lm[:, 32, :2] = [35, 195], [34, 210]     # right heel, right toe
    assert toes_forward_in_horse_stance(lm, times, 0, 9, "any", {})[0]
    lm[:, 32, :2] = [0, 205]                          # right toe turned out by 0.35 torso lengths
    passed, measured = toes_forward_in_horse_stance(lm, times, 0, 9, "any", {})
    assert not passed and measured.startswith("right")
    lm[:, 31, :2] = [50, 205]                         # left toe turned in: the whole body is turned, not judged
    assert toes_forward_in_horse_stance(lm, times, 0, 9, "any", {}) is None


def test_a_long_stop_is_found_but_not_the_slow_strike():
    from form_checks import long_stops, form_time
    times = np.arange(0, 20, 1 / 30)
    lm = pose(len(times))
    lm[:, 15, 0] = 80 + 40 * np.sin(times * 6)        # the left hand keeps moving...
    stop = (times > 8) & (times < 12)
    lm[stop, 15, 0] = lm[np.argmax(stop) - 1, 15, 0]  # ...except for 4 s, from 8 to 12 s
    f = lambda s: int(s * 30)
    steps = [("a", f(0.5), f(5)), ("b", f(5), f(14)), ("c", f(14), f(16)), ("d", f(16), f(19.5))]
    found = long_stops(lm, times, steps)
    assert list(found) == [2] and found[2][0]["deduction"] == 0.3
    slow = [("a", f(0.5), f(5)), ("slow strike", f(5), f(14)), ("c", f(14), f(16)), ("d", f(16), f(19.5))]
    assert long_stops(lm, times, slow) == {}          # slow on purpose: not a stop
    seconds, over = form_time(times, steps)
    assert abs(seconds - 19.0) < 0.1 and not over     # 0.5 s to 19.5 s, well under 90 s
