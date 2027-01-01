# Elite range for every step that can be trusted, from references/steps.csv.
# A team or pair clip only counts for a step when its athletes end it at the same time (within 0.25 s).
# Angles only come from clips filmed from the front or the rear (references/clips.yaml), since they
# look different from a corner. Timing comes from every clip.
# Arm angles are left out on the steps where the camera sees the athlete's back, since the body hides
# the arms there. For a front camera these are rules.yaml's from_behind steps; for a rear camera, the rest.
# A measurement only becomes a rule when the elites agree on it (their spread is small).
# Usage: python pipeline/summarise_steps.py [references/steps.csv] [my_steps.csv]
import csv
import sys
from collections import defaultdict
import numpy as np
import yaml
from measure_steps import MEASURES
from kta import back_to_camera

SYNC_S = 0.25
MIN_STEP_S = 0.2                                                # a step squeezed into less time was not found properly
AGREE = {"duration_s": 0.4, "stance": 0.5, "trunk_lean": 15}   # largest elite spread that still counts as agreeing
AGREE_DEG = 20                                                  # for the joint angles
MARGIN = {"duration_s": 0.1, "stance": 0.1}                     # how far outside the elite range before it counts
MARGIN_DEG = 5                                                  # (2D estimates and only a few elites)
MIN_ATHLETES = 3                                                # different athletes needed for a rule
TRIM_FROM = 6                                                   # with this many values, drop the most extreme at each end
KICKS = ("double side kick", "front kick", "side kick")         # a kick step ends on the landing, not a held pose
ARMS = ("left_elbow", "right_elbow", "left_shoulder", "right_shoulder")
ON_LINE = ("front", "rear")                                     # cameras on the form's front-to-back line




def load_clips(path="references/clips.yaml"):
    return yaml.safe_load(open(path, encoding="utf-8"))


def trusted_rows(rows, clips=None):
    """{step: [rows]} that can be trusted.
    - Steps listed as bad_steps for a clip in references/clips.yaml are left out.
    - A team or pair clip only counts for a step when its athletes end it at the same time.
      In a team of three, one athlete may be left out as an outlier.
    - A step squeezed into less than MIN_STEP_S was not found properly.
    A solo clip has no partner to check against. Its mistakes are caught by the trimming in step_ranges."""
    clips = clips or {}
    by_clip = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if int(r["step"]) not in clips.get(r["clip"], {}).get("bad_steps", []):
            by_clip[r["clip"]][int(r["step"])].append(r)
    good = defaultdict(list)
    for clip, by_step in by_clip.items():
        for step, group in by_step.items():
            group = [r for r in group if float(r["duration_s"]) >= MIN_STEP_S]
            if len(group) >= 3:
                ends = np.array([float(r["end_s"]) for r in group])
                if ends.max() - ends.min() > SYNC_S:
                    group = [r for i, r in enumerate(group) if i != np.argmax(np.abs(ends - np.median(ends)))]
            if len(group) >= 2:
                ends = [float(r["end_s"]) for r in group]
                if max(ends) - min(ends) > SYNC_S:
                    continue
            if group:
                good[step] += group
    return dict(sorted(good.items()))


def step_ranges(rows, clips=None, from_behind=()):
    """{step: {measure: (n, low, median, high, agree)}} for the trusted steps.
    clips: references/clips.yaml. Without it every clip counts for every measurement.
    from_behind: rules.yaml's from_behind steps, to leave out arm angles the camera cannot see.
    A step's time is only used when the same athlete's step before it is trusted too, since it starts there.
    With TRIM_FROM values or more, the lowest and highest are left out, so one wrong label cannot
    stretch the range."""
    clips = clips or {}
    good = trusted_rows(rows, clips)
    ok = {(r["clip"], r["athlete"], int(r["step"])) for group in good.values() for r in group}
    camera = lambda r: clips.get(r["clip"], {}).get("camera", "front")
    who = lambda r: (clips.get(r["clip"], {}).get("same_athlete_as", r["clip"]), r["athlete"])
    out = {}
    for step, group in good.items():
        out[step] = {}
        is_kick = group[0]["name"].startswith(KICKS)
        for m in MEASURES:
            if m == "duration_s":
                use = [r for r in group if (r["clip"], r["athlete"], step - 1) in ok]
            elif is_kick:
                continue
            else:
                use = [r for r in group if camera(r) in ON_LINE]
                if m in ARMS:
                    use = [r for r in use if step not in back_to_camera(from_behind, step, camera(r))]
            use = [r for r in use if r[m] not in ("", "nan") and not np.isnan(float(r[m]))]
            if len({who(r) for r in use}) < MIN_ATHLETES:
                continue
            v = np.sort([float(r[m]) for r in use])
            if len(v) >= TRIM_FROM:
                v = v[1:-1]
            limit = AGREE.get(m, AGREE_DEG)
            out[step][m] = (len(v), float(v.min()), float(np.median(v)), float(v.max()), float(v.max() - v.min()) <= limit)
    return out


def elite_notes(values, ranges):
    """A note for each measurement the elites agree on that is outside their range (with a margin)."""
    out = []
    for m, (n, lo, med, hi, agree) in ranges.items():
        v = values.get(m)
        if not agree or v is None or np.isnan(v):
            continue
        margin = MARGIN.get(m, MARGIN_DEG)
        if max(lo - v, v - hi) > margin:
            unit = " s" if m == "duration_s" else ("" if m == "stance" else " deg")
            d = 0 if unit == " deg" else 2
            label = "time" if m == "duration_s" else m.replace("_", " ")
            out.append(f"{label} {v:.{d}f}{unit} (elite {lo:.{d}f}-{hi:.{d}f})")
    return out


def grade_step(values, ranges):
    """Grade one step of my video against the elite ranges for that step.
    Only measurements the elites agree on count. PERFECT if every one is inside the elite range
    (with a small margin), GOOD if any is outside. None if the step has no elite rules.
    Returns (grade, notes)."""
    if not any(r[4] for r in ranges.values()):
        return None, []
    notes = elite_notes(values, ranges)
    return ("GOOD" if notes else "PERFECT"), notes


def with_mirrors(ranges, mirrors):
    """Fill in steps the elites cannot be trusted on from the same step on the other side,
    with left and right swapped. mirrors: [[step, step], ...] from rules.yaml."""
    out = dict(ranges)
    swap = lambda m: m.replace("left", "@").replace("right", "left").replace("@", "right")
    for a, b in mirrors:
        for have, missing in ((a, b), (b, a)):
            if have in ranges and missing not in ranges:
                out[missing] = {swap(m): r for m, r in ranges[have].items()}
    return out


# What each check judges. USATKD 1.2.2 takes 0.1 each time a stance, a hand technique or a foot
# technique is not done as explained, so a step can lose a deduction for each of these.
# Two checks on the same thing (a punch too high and bent) are one mistake.
STANCE_CHECKS = ("forward_stance_back_knee_straight", "horse_stance_upright", "toes_forward_in_horse_stance",
                 "walking_stance_knees_straight", "back_stance_shin")
KICK_CHECKS = ("setup_kick_knee_height", "high_kick_face_height", "hand_above_hip_during_kick",
               "head_above_hips_in_kick", "front_kick_face_height", "arm_pulled_back_in_kick")


def part(result):
    """Which part of the step a check judges: stance, hands, kick, timing, kihap or stop."""
    check = result.get("check")
    if check in STANCE_CHECKS:
        return "stance"
    if check in KICK_CHECKS or "supporting foot" in result["what"]:
        return "kick"
    if check in ("kihap", "stop"):          # major mistakes, each on its own
        return check
    if check is None:                      # transition checks: hands and stance finishing together
        return "timing"
    return "hands"


def judge_step(kta_results, ranges, values, transitions=()):
    """Grade one step with everything that applies to it, and what it costs off accuracy (4.0).
    Following the USATKD rules (Article 16):
    - accuracy: a failed KTA check or transition check makes the step a MISS. A judge takes 0.1 for
      each minor mistake (1.2.2: each time a stance, hand or foot technique is wrong) and 0.3 for a
      major one, so a step loses one deduction for each part that is wrong (see part()).
    - presentation: being outside the elite range (a lower kick, a slower step) is not an accuracy
      mistake. Presentation is judged on the whole performance, not per step, so it costs nothing here
      and only shows as a note: PERFECT inside the elite range, GOOD outside it.
    A step with only KTA or transition checks, all passed, is PERFECT.
    Returns (grade or None, notes, deduction)."""
    checks = list(kta_results) + list(transitions)
    failed = [r for r in checks if not r["passed"]]
    if failed:
        notes, cost = [], 0.0
        for name in dict.fromkeys(part(r) for r in failed):       # each wrong part once, in order
            group = [r for r in failed if part(r) == name]
            worst = max(r["deduction"] for r in group)
            cost += worst
            group_notes = [f"{r['measured']} (rule: {r['what']})" if r.get("measured") else r["what"] for r in group]
            group_notes[-1] += f" (-{worst})"
            notes += group_notes
        return "MISS", notes, round(cost, 1)
    grade, notes = grade_step(values, ranges) if ranges else (None, [])
    if grade is None and checks:
        grade = "PERFECT"
    return grade, notes, 0.0


if __name__ == "__main__":
    rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "references/steps.csv")))
    mine = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[2]))} if len(sys.argv) > 2 else {}
    names = {int(r["step"]): r["name"] for r in rows}
    from_behind = yaml.safe_load(open("rules.yaml"))["koryo"]["from_behind"]
    for step, ranges in step_ranges(rows, load_clips(), from_behind).items():
        rules = [m for m, r in ranges.items() if r[4]]
        line = f"step {step:2d} ({len(rules)} rules) {names[step][:45]}"
        if step in mine:
            grade, notes = grade_step({m: float(mine[step][m]) for m in MEASURES}, ranges)
            line += f"  ->  {grade}  " + "; ".join(notes)
        print(line)
