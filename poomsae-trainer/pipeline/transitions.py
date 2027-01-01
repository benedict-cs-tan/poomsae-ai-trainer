# How a step is done, not just how it ends. Two small mistakes from the KTA rules (page 29):
# - the stance and the hand technique do not finish together
# - the supporting foot moves during a kick (a shuffle, a hop, or losing balance)
import numpy as np
from measure import smooth, fill_gaps

FEET = (27, 28)       # ankles
HANDS = (15, 16)      # wrists


def torso_lengths(lm):
    sho = (lm[:, 11, :2] + lm[:, 12, :2]) / 2
    hip = (lm[:, 23, :2] + lm[:, 24, :2]) / 2
    return np.linalg.norm(sho - hip, axis=1)


def settle_time(speed, times, s, e, still=1.0):
    """Last moment in the step where something was still moving faster than `still` torso lengths/s.
    That is when it settled into its end position."""
    moving = np.where(speed[s:e + 1] > still)[0]
    return float(times[s + moving[-1]]) if len(moving) else float(times[s])


def sync_gap(lm, times, s, e):
    """Seconds between the stance settling and the hands settling at the end of a step.
    + means the hands finish after the stance, - means before.
    The stance is the two feet relative to each other, and the hands are measured from the
    shoulders, so the camera panning does not count as movement."""
    dt = float(np.median(np.diff(times)))
    n = max(3, int(0.1 / dt) // 2 * 2 + 1)
    t = smooth(fill_gaps(torso_lengths(lm)), n)
    feet = lm[:, FEET[0], :2] - lm[:, FEET[1], :2]
    sho = (lm[:, 11, :2] + lm[:, 12, :2]) / 2
    feet_speed = np.linalg.norm(np.diff(feet, axis=0), axis=1) / t[1:] / dt
    hand_speed = np.max([np.linalg.norm(np.diff(lm[:, w, :2] - sho, axis=0), axis=1) for w in HANDS], axis=0) / t[1:] / dt
    feet_speed = smooth(fill_gaps(np.append(feet_speed, 0)), n)
    hand_speed = smooth(fill_gaps(np.append(hand_speed, 0)), n)
    return settle_time(hand_speed, times, s, e) - settle_time(feet_speed, times, s, e)


def support_foot_shift(lm, times, start, end, side):
    """How far the supporting foot travels during a kick, in torso lengths: the furthest the
    standing ankle gets from where it was when the kick started. A heel turning on the spot (which
    KTA wants in a side kick) moves it a little; a shuffle or a hop moves it a lot."""
    standing = 27 if side == "right" else 28        # the other leg's ankle
    t = np.nanmedian(torso_lengths(lm[start:end + 1]))
    base = np.nanmedian(lm[start:start + 3, standing, :2], axis=0)
    path = lm[start:end + 1, standing, :2]
    return float(np.nanmax(np.linalg.norm(path - base, axis=1)) / t)


MAX_REAL_SHIFT = 1.2    # torso lengths (about 60 cm). On my Nov 18 practice the left kick read 4.71, over 2 m,
                        # which can only be the tracker losing the foot.


def run_transitions(lm, times, steps, rules, from_behind=()):
    """Both checks on every step they apply to, as {step number: [result dicts]} like the KTA checks.
    rules: rules.yaml koryo: transitions."""
    from kta import kicks_in_step
    results = {}
    for n, (name, s, e) in enumerate(steps, 1):
        if e <= s:
            continue
        if name.startswith("double side kick"):
            side = "left" if "left" in name else "right"
            setup, high = kicks_in_step(lm, times, s, e, side)
            if high:
                shift = support_foot_shift(lm, times, (setup or high)["start"], high["end"], side)
                if shift > MAX_REAL_SHIFT:      # the foot cannot slide that far in a kick: tracking lost it, not judged
                    continue
                results.setdefault(n, []).append({
                    "what": "supporting foot stays put during the kick", "passed": not shift > rules["support_foot"],
                    "measured": f"supporting foot moved {shift:.2f} torso lengths", "deduction": 0.1, "page": 29})
        elif not name.startswith(("front kick", "side kick", "slow", "step forward")) and n not in from_behind:
            gap = sync_gap(lm, times, s, e)
            when = "after" if gap > 0 else "before"
            results.setdefault(n, []).append({
                "what": "stance and hands finish together", "passed": abs(gap) <= rules["sync_s"],
                "measured": f"hands settled {abs(gap):.2f} s {when} the stance", "deduction": 0.1, "page": 29})
    return results
