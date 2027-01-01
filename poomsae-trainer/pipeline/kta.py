# Checks from the Korea Taekwondo Association (KTA) 2026 Poomsae Competition Rules.
# Each check compares body points at the right moment of a step: a foot against the knee or nose,
# a wrist against the hips, a knee angle in a stance. Which steps each check runs on, and the KTA
# page it comes from, are in rules.yaml (koryo: kta).
# The image y axis grows downwards, so "higher" means a smaller y.
import numpy as np
from measure import joint_angle, leg_signals, find_kicks, find_double_kick, find_single_kick, body_speed

SIDE = {"left": {"sho": 11, "elb": 13, "wri": 15, "hip": 23, "kne": 25, "ank": 27, "heel": 29, "toe": 31},
        "right": {"sho": 12, "elb": 14, "wri": 16, "hip": 24, "kne": 26, "ank": 28, "heel": 30, "toe": 32}}
OTHER = {"left": "right", "right": "left"}


def at(lm, f, n=2):
    """Body points at frame f, as the median over a few frames around it (less jitter)."""
    return np.nanmedian(lm[max(0, f - n):f + n + 1, :, :2], axis=0)


def torso(p):
    return np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2)


def hip_y(p):
    return (p[23, 1] + p[24, 1]) / 2


def shoulder_y(p):
    return (p[11, 1] + p[12, 1]) / 2


def philtrum_y(p):
    """Halfway between the nose and the corners of the mouth."""
    return p[0, 1] + 0.5 * ((p[9, 1] + p[10, 1]) / 2 - p[0, 1])


def solar_plexus_y(p):
    """About a third of the way from the shoulders down to the hips."""
    return shoulder_y(p) + 0.35 * (hip_y(p) - shoulder_y(p))


def foot_top(p, side):
    """Highest point of the foot (ankle, heel or toe)."""
    s = SIDE[side]
    return min(p[s["ank"], 1], p[s["heel"], 1], p[s["toe"], 1])


def elbow_angle(p, side):
    s = SIDE[side]
    return float(joint_angle(p[None, s["sho"]], p[None, s["elb"]], p[None, s["wri"]])[0])


def knee_angle(p, side):
    s = SIDE[side]
    return float(joint_angle(p[None, s["hip"]], p[None, s["kne"]], p[None, s["ank"]])[0])


def kicks_in_step(lm, times, s, e, side):
    """(setup, high) for a double side kick in this step, or (None, high) for a single kick."""
    knee, lift = leg_signals(lm, side)
    pair = find_double_kick([k for k in find_kicks(knee, times) if s <= k["peak"] <= e], lift, times)
    if pair:
        return pair
    return None, find_single_kick(knee, lift, times, s, e)


def highest_foot(lm, kick, side):
    """Frame and body points where the kicking foot is highest during a kick."""
    frames = range(kick["start"], kick["end"] + 1)
    f = min(frames, key=lambda f: foot_top(lm[f, :, :2], side) if not np.isnan(lm[f, 0, 0]) else np.inf)
    return f, at(lm, f, 1)


# Each check returns (passed, what was measured) or None if it cannot be measured in this step.

def setup_kick_knee_height(lm, times, s, e, side, rule):
    setup, high = kicks_in_step(lm, times, s, e, side)
    if setup is None:
        return None
    f, p = highest_foot(lm, setup, side)
    gap = (p[SIDE[OTHER[side]]["kne"], 1] - foot_top(p, side)) / torso(p)     # + means the foot is above the knee
    return gap >= -0.05, f"first kick {gap:+.2f} torso lengths from the standing knee"


def high_kick_face_height(lm, times, s, e, side, rule):
    setup, high = kicks_in_step(lm, times, s, e, side)
    if high is None:
        return None
    f, p = highest_foot(lm, high, side)
    gap = (p[0, 1] - foot_top(p, side)) / torso(p)                          # foot against the nose
    return gap >= -0.1, f"kick {gap:+.2f} torso lengths from the nose"


def hand_above_hip_during_kick(lm, times, s, e, side, rule):
    """Measured along the torso, not straight down the picture: in a side kick the whole body tilts,
    so a hand at chest height can be lower in the picture than the hips. (Checked on the elites:
    measured down the picture, none of the 10 medallist kicks passed.)"""
    setup, high = kicks_in_step(lm, times, s, e, side)
    if high is None:
        return None
    low = 0
    for f in range(high["start"], high["end"] + 1):     # the judged (high) kick
        p = lm[f, :, :2]
        sho, hip = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
        axis = (hip - sho) / (np.linalg.norm(hip - sho) + 1e-9)
        along = [np.dot(p[w] - sho, axis) / np.linalg.norm(hip - sho) for w in (15, 16)]   # 1 = at the hips
        if max(along) > 1.15:            # clearly below, not level with the hip bone
            low += 1
    low_s = low * float(np.median(np.diff(times)))
    return low_s < 0.1, f"a hand below the hips for {low_s:.2f} s"


def head_above_hips_in_kick(lm, times, s, e, side, rule):
    setup, high = kicks_in_step(lm, times, s, e, side)
    if high is None:
        return None
    f, p = highest_foot(lm, high, side)
    gap = (hip_y(p) - p[0, 1]) / torso(p)
    return gap > 0, f"head {gap:+.2f} torso lengths above the hips"


def front_kick_face_height(lm, times, s, e, side, rule):
    return high_kick_face_height(lm, times, s, e, side, rule)


def arm_pulled_back_in_kick(lm, times, s, e, side, rule):
    setup, high = kicks_in_step(lm, times, s, e, side)
    if high is None:
        return None
    f, p = highest_foot(lm, high, side)
    angle = elbow_angle(p, side)
    return angle < 150, f"arc hand arm at {angle:.0f} deg during the kick"


def hand_at_height(p, side, low_y, high_y, label):
    """Wrist between two heights (high_y is above low_y in the picture)."""
    y = p[SIDE[side]["wri"], 1]
    t = torso(p)
    ok = high_y - 0.05 * t <= y <= low_y + 0.05 * t
    off = (y - (low_y + high_y) / 2) / t
    return ok, f"hand {'below' if off > 0 else 'above'} {label} by {abs(off):.2f} torso lengths" if not ok else f"hand at {label}"


# Target heights for the hand checks: (name, (top, bottom) in the picture). Also used to draw the
# ghost target in the replay, so the check and the picture always agree.
HEIGHTS = {
    "hand_at_neck_or_philtrum": ("neck or philtrum height", lambda p, t: (philtrum_y(p) - 0.1 * t, shoulder_y(p) + 0.1 * t)),
    "hand_at_solar_plexus": ("solar plexus height", lambda p, t: (solar_plexus_y(p) - 0.2 * t, solar_plexus_y(p) + 0.2 * t)),
    "hand_at_lower_abdomen": ("lower abdomen height", lambda p, t: (hip_y(p) - 0.35 * t, hip_y(p) + 0.15 * t)),
}


def height_band(p, check):
    """(top y, bottom y) of a hand check's target height for body points p."""
    return HEIGHTS[check][1](p, torso(p))


def hand_check(lm, e, side, check):
    p = at(lm, e)
    top, bottom = height_band(p, check)
    return hand_at_height(p, side, bottom, top, HEIGHTS[check][0])


def hand_at_neck_or_philtrum(lm, times, s, e, side, rule):
    return hand_check(lm, e, side, "hand_at_neck_or_philtrum")


def hand_at_solar_plexus(lm, times, s, e, side, rule):
    return hand_check(lm, e, side, "hand_at_solar_plexus")


def hand_at_lower_abdomen(lm, times, s, e, side, rule):
    return hand_check(lm, e, side, "hand_at_lower_abdomen")


def arm_straight(lm, times, s, e, side, rule):
    angle = elbow_angle(at(lm, e), side)
    return angle >= 150, f"elbow {angle:.0f} deg"


def strike_on_landing(lm, times, s, e, side, rule):
    took = float(times[e] - times[s])
    return took <= rule.get("max_s", 0.6), f"strike {took:.2f} s after landing"


def press_moment(lm, times, s, e, side):
    """When the press lands in a press-then-strike step: the pressing hand rises to its highest point,
    comes down, and stops. On my video the stop is right at solar plexus height (32.2 s)."""
    wri = SIDE[side]["wri"]
    dt = float(np.median(np.diff(times)))
    y = lm[s:e + 1, wri, 1]
    if np.isnan(y).all():
        return None
    top = s + int(np.nanargmin(y))
    a, b = top + int(0.1 / dt), min(e, top + int(0.8 / dt))
    if b - a < 3:
        return None
    move = np.linalg.norm(np.diff(lm[a:b + 1, wri, :2], axis=0), axis=1)
    move = np.convolve(np.nan_to_num(move, nan=1e9), np.ones(3) / 3, mode="same")
    return a + int(np.argmin(move))


def press_at_solar_plexus(lm, times, s, e, side, rule):
    f = press_moment(lm, times, s, e, side)
    if f is None:
        return None
    p = at(lm, f)
    t = torso(p)
    return hand_at_height(p, side, solar_plexus_y(p) + 0.2 * t, solar_plexus_y(p) - 0.2 * t, "solar plexus height")


def walking_stance_knees_straight(lm, times, s, e, side, rule):
    f = press_moment(lm, times, s, e, side)
    if f is None:
        return None
    p = at(lm, f)
    bent = min(knee_angle(p, "left"), knee_angle(p, "right"))
    return bent >= 155, f"more bent knee {bent:.0f} deg in walking stance"


def elbow_at_solar_plexus(lm, times, s, e, side, rule):
    p = at(lm, e)
    y, t = p[SIDE[side]["elb"], 1], torso(p)
    off = (y - solar_plexus_y(p)) / t
    return abs(off) <= 0.25, f"elbow {abs(off):.2f} torso lengths {'below' if off > 0 else 'above'} the solar plexus"


def slow_strike_duration(lm, times, s, e, side, rule):
    took = float(times[e] - times[s])
    return rule.get("min_s", 6) <= took <= rule.get("max_s", 10), f"slow strike took {took:.1f} s"


def elbows_not_locked(lm, times, s, e, side, rule):
    p = at(lm, e)
    straightest = max(elbow_angle(p, "left"), elbow_angle(p, "right"))
    return straightest <= 172, f"straightest elbow {straightest:.0f} deg"


def forward_stance_back_knee_straight(lm, times, s, e, side, rule):
    p = at(lm, e)
    back = max(knee_angle(p, "left"), knee_angle(p, "right"))
    return back >= 155, f"back knee {back:.0f} deg"     # 155: the back leg is foreshortened in 2D


def back_stance_shin(lm, times, s, e, side, rule):
    """KTA: the back knee is bent so the shin is at 60 to 70 deg to the floor. The back shin is the
    one leaning more."""
    p = at(lm, e)
    angles = []
    for sd in ("left", "right"):
        shin = p[SIDE[sd]["ank"]] - p[SIDE[sd]["kne"]]
        angles.append(np.degrees(np.arctan2(abs(shin[1]), abs(shin[0]) + 1e-9)))   # 90 = upright
    back = min(angles)
    return rule.get("min_deg", 55) <= back <= rule.get("max_deg", 75), f"back shin {back:.0f} deg to the floor"


def toes_forward_in_horse_stance(lm, times, s, e, side, rule):
    """KTA page 38: in horse-riding stance the inner edges of the feet are parallel, so the toes
    point forward. Facing the camera, a foot pointing forward has its toe straight below its heel.
    A toe turned out shows up as a sideways shift away from the body (torso lengths).
    If one toe points out and the other in, the whole body is turned a little, so it is not judged."""
    p = at(lm, e)
    mid = (p[23, 0] + p[24, 0]) / 2
    out = {}
    for sd in ("left", "right"):
        s_ = SIDE[sd]
        away = np.sign(p[s_["ank"], 0] - mid)            # which way is away from the body for this foot
        out[sd] = (p[s_["toe"], 0] - p[s_["heel"], 0]) * away / torso(p)
    if min(out.values()) < -0.05:
        return None
    worst = max(out, key=out.get)
    return out[worst] <= rule.get("max_out", 0.29), f"{worst} toes turned out {out[worst]:.2f} torso lengths"


def horse_stance_upright(lm, times, s, e, side, rule):
    p = at(lm, e)
    torso_v = (p[11] + p[12]) / 2 - (p[23] + p[24]) / 2
    lean = float(np.degrees(np.arccos(np.clip(-torso_v[1] / np.linalg.norm(torso_v), -1, 1))))
    return lean <= 10, f"upper body leaning {lean:.0f} deg"


CHECKS = {name: fn for name, fn in globals().items() if callable(fn) and name in (
    "setup_kick_knee_height", "high_kick_face_height", "hand_above_hip_during_kick", "head_above_hips_in_kick",
    "front_kick_face_height", "arm_pulled_back_in_kick", "hand_at_neck_or_philtrum", "hand_at_solar_plexus",
    "hand_at_lower_abdomen", "arm_straight", "strike_on_landing", "press_at_solar_plexus",
    "walking_stance_knees_straight", "elbow_at_solar_plexus", "slow_strike_duration", "elbows_not_locked",
    "forward_stance_back_knee_straight", "back_stance_shin", "horse_stance_upright", "toes_forward_in_horse_stance")}


# Checks that still work with my back to the camera (stances). The rest need to see the hands or the
# kicking foot, which my body hides from behind.
FROM_BEHIND_OK = ("forward_stance_back_knee_straight", "horse_stance_upright", "slow_strike_duration",
                  "strike_on_landing")


def back_to_camera(from_behind, n_steps, camera="front"):
    """Steps where the camera sees the athlete's back. rules.yaml's from_behind is for a camera at the
    front of the form. A camera at the back sees the back on all the other steps instead."""
    if camera == "rear":
        return [n for n in range(1, n_steps + 1) if n not in from_behind]
    return list(from_behind)


def not_judged(n, name, kta_rules, results, hidden):
    """A disclaimer for step n when some of it could not be judged, or None.
    results: every check that ran on the step (KTA, kihap, transitions). hidden: back_to_camera steps.
    A clip filmed from behind scores higher partly because it judges less, so the athlete is told."""
    out = []
    expected = {r["check"] for r in kta_rules if n in r["steps"]}
    missed = expected - {r.get("check") for r in results}
    if missed:
        why = "hands hidden from this camera" if n in hidden else "body not seen clearly"
        out.append(f"{'partly judged' if results else 'not judged'}: {why}")
    elif not results:
        out.append("not judged: no accuracy check for this move yet")
    if "kihap" in name and not any(r.get("check") == "kihap" for r in results):
        out.append("kihap not judged: too noisy to hear")
    return "; ".join(out) or None


def run_kta(lm, times, steps, kta_rules, from_behind=()):
    """Run every KTA check on the steps it applies to.
    steps: [(name, start, end)] from label_steps. from_behind: steps filmed from behind (rules.yaml).
    Returns {step number: [result dicts]}."""
    results = {}
    for rule in kta_rules:
        for step, side in rule["steps"].items():
            if step > len(steps):
                continue
            if step in from_behind and rule["check"] not in FROM_BEHIND_OK:
                continue
            name, s, e = steps[step - 1]
            if e <= s:
                continue
            out = CHECKS[rule["check"]](lm, times, s, e, side, rule)
            if out is None:
                continue
            passed, measured = out
            if "nan" in measured:          # a body point was missing, so this cannot be judged
                continue
            results.setdefault(step, []).append({"check": rule["check"], "side": side, "what": rule["what"], "passed": bool(passed),
                                                 "measured": measured, "deduction": rule.get("deduction", 0.1),
                                                 "page": rule["page"]})
    return results
