# Find the Koryo double side kick in a landmarks file, give each kick's timestamps,
# and check the judged kick against rules.yaml.
# Usage: python pipeline/check_rules.py <poses.npz> <left|right> [start_s end_s]
import sys
import numpy as np
import yaml
from clean import load_poses
from measure import leg_signals, find_kicks, find_double_kick, hold_time


def check_kick(knee_deg, hold_s, height, rules):
    """Compare one kick's measurements with the rules. Returns a list of (name, value, target, result)."""
    results = []
    results.append(("knee lockout (deg)", knee_deg, rules["knee_lockout_deg"],
                    "PASS" if knee_deg >= rules["knee_lockout_deg"] else "FAIL"))
    results.append(("hold time (s)", hold_s, rules["hold_s"],
                    "PASS" if hold_s >= rules["hold_s"] else "FAIL"))
    if rules["min_height"] is None:
        results.append(("height (torso lengths)", height, None, "not set yet"))
    else:
        results.append(("height (torso lengths)", height, rules["min_height"],
                        "PASS" if height >= rules["min_height"] else "FAIL"))
    return results


# how to print each measurement: (label, decimals, unit)
SHOW = {"knee_deg": ("knee", 0, " deg"), "height": ("height", 1, ""), "hold_s": ("hold", 2, " s"),
        "gap_s": ("rhythm gap", 2, " s"), "rechamber_deg": ("rechamber", 0, " deg")}


def show(key, value):
    label, decimals, unit = SHOW[key]
    return f"{label} {value:.{decimals}f}{unit}"


def grade_kick(timing, rules, elite):
    """MISS if the kick breaks a rule, GOOD if it passes but is outside the elite range, else PERFECT.

    timing comes from kick_timing, elite from summarise_references.summarise.
    Returns (grade, notes), where each note says what was off and by how much.
    """
    notes = []
    checks = check_kick(timing["knee_deg"], timing["hold_s"], timing["height"], rules)
    for key, (name, value, target, result) in zip(["knee_deg", "hold_s", "height"], checks):
        if result == "FAIL":
            notes.append(f"{show(key, value)} (rule {target}+)")
    if notes:
        return "MISS", notes

    for key, direction in rules["elite_compare"].items():
        n, low, median, high = elite[key]
        value = timing[key]
        too_low = value < low and direction in ("low", "both")
        too_high = value > high and direction in ("high", "both")
        if too_low or too_high:
            label, decimals, unit = SHOW[key]
            notes.append(f"{show(key, value)} (elite {low:.{decimals}f}-{high:.{decimals}f})")
    return ("GOOD", notes) if notes else ("PERFECT", notes)


def main():
    pose_path, side = sys.argv[1], sys.argv[2]
    rules = yaml.safe_load(open("rules.yaml"))["koryo"]["double_side_kick"]

    data = np.load(pose_path)
    lm = load_poses(pose_path)[0][:, 0]       # tracked and cleaned (clean.py)
    times = data["times"]

    # optional time window, for clips with more than one double side kick
    if len(sys.argv) > 4:
        keep = (times >= float(sys.argv[3])) & (times <= float(sys.argv[4]))
        lm, times = lm[keep], times[keep]

    knee, lift = leg_signals(lm, side)
    kicks = find_kicks(knee, times)
    pair = find_double_kick(kicks, lift, times)
    if pair is None:
        print(f"No double side kick found on the {side} leg ({len(kicks)} single kicks found).")
        return

    print(f"Double side kick, {side} leg")
    for n, k in enumerate(pair, 1):
        label = "judged" if n == rules["judged_kick"] else "setup"
        print(f"  kick {n} ({label}): start {times[k['start']]:.2f}s  peak {times[k['peak']]:.2f}s  "
              f"end {times[k['end']]:.2f}s  knee {knee[k['peak']]:.0f} deg  height {lift[k['peak']]:.2f}")

    judged = pair[rules["judged_kick"] - 1]
    p = judged["peak"]
    dt = np.median(np.diff(times))
    hold = hold_time(knee, lift, p, dt, lock_deg=rules["knee_lockout_deg"])

    print(f"Rule checks on kick {rules['judged_kick']}:")
    for name, value, target, result in check_kick(knee[p], hold, lift[p], rules):
        target_text = "-" if target is None else f">= {target}"
        print(f"  {name:24s} {value:6.2f}   {target_text:8s} {result}")


if __name__ == "__main__":
    main()
