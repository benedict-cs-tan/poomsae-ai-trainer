# Presentation (6.0) is judged once, for the whole form, after it ends (USATKD 1.3.2). It is more
# subjective than accuracy, so the tool gives no number for it. It turns the USATKD descriptions into
# measures, compares them with the elites, and gives pointers: what is already at elite level and what
# to work on. Accuracy stays the score.
#   speed and power (1.3.3): "a soft start, accelerating ... maximum effect"
#       peak_at: where in each move the hand or foot is fastest (0 = start, 1 = end). Later is better.
#       peak_speed: how fast the fastest hand or foot gets (torso lengths per second).
#   rhythm and tempo (1.3.4): "the greatest power at the instant of the strike", and deduct
#   "if the speed, power and rhythm are presented with no changes from the start to the end"
#       stop_s: time from peak speed until the limb is nearly still. Shorter is crisper.
#       variation: how much peak speed changes from move to move. Low means one flat rhythm.
#   expression of energy (1.3.5): "range of movement ... big enough for the performer's physique", posture
#       in_range: share of end-pose measurements inside the elite range (from summarise_steps).
#       lean: median upper body lean from upright (deg). Lower is better.
# Eyes, focus, attitude and the uniform cannot be seen in 2D, so they are left out.
# On my Brown ECTC rounds the flattest rhythm came with my lowest presentation score from the judges.
import numpy as np
from measure import smooth, fill_gaps, L_HIP, R_HIP, L_SHO, R_SHO

LIMBS = [15, 16, 27, 28]          # wrists and ankles
STILL = 0.25                      # "nearly still": below this share of the peak speed
# measure: (category, which way is better)
MEASURES = {"peak_at": ("speed and power", "high"), "peak_speed": ("speed and power", "high"),
            "stop_s": ("rhythm and tempo", "low"), "variation": ("rhythm and tempo", "high"),
            "in_range": ("expression of energy", "high"), "lean": ("expression of energy", "low")}
WORK_ON = 0.5                     # half elite ranges worse than the elite median before it is something to work on
MIN_FPS_STOP = 50                 # below this frame rate the blur makes every stop look slow, so stop_s is skipped
# measure: (what it means when at elite level, what to work on when worse)
POINTERS = {
    "peak_at": ("moves accelerate into the finish, like the elites",
                "moves reach top speed early: start softer and accelerate into the end of each move"),
    "peak_speed": ("hand and foot speed at elite level",
                   "hands and feet are slower than the elites at their fastest"),
    "stop_s": ("sharp finishes, like the elites",
               "moves take longer to stop than the elites: finish sharply at the moment of the strike or block"),
    "variation": ("clear changes of speed between moves",
                  "rhythm is flatter than the elites: moves run at about the same speed, so vary the speed and emphasise the key techniques"),
    "in_range": ("end poses mostly inside the elite range",
                 "fewer end poses inside the elite range: stances and extensions could be bigger"),
    "lean": ("upright posture", "upper body leans more than the elites"),
}


def limb_speed(lm, times):
    """Speed of each wrist and ankle, measured from the middle of the hips and scaled by the torso
    length, so walking and camera zoom do not count. Shape (frames, 4), torso lengths per second."""
    xy = lm[:, :, :2]
    hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    torso = np.linalg.norm((xy[:, L_SHO] + xy[:, R_SHO]) / 2 - hip, axis=1)
    dt = np.median(np.diff(times))
    torso = smooth(fill_gaps(torso), max(3, int(0.5 / dt) // 2 * 2 + 1))
    rel = (xy[:, LIMBS] - hip[:, None]) / torso[:, None, None]
    speed = np.linalg.norm(np.diff(rel, axis=0), axis=2) / dt
    speed = np.vstack([speed, speed[-1:]])
    n = max(3, int(0.1 / dt) // 2 * 2 + 1)
    return np.column_stack([smooth(fill_gaps(speed[:, i]), n) for i in range(len(LIMBS))])


def move_measures(speed, times, steps):
    """peak_at, peak_speed and stop_s for every quick move (not the slow strike or a step forward)."""
    dt = np.median(np.diff(times))
    fastest = np.nanmax(speed, axis=1)
    rows = []
    for name, s, e in steps:
        if name.startswith(("slow", "step forward")) or e - s < 3:
            continue
        f = s + int(np.nanargmax(fastest[s:e + 1]))
        peak = fastest[f]
        after = np.where(fastest[f:min(len(fastest), e + int(0.5 / dt))] < STILL * peak)[0]
        rows.append({"peak_at": (f - s) / (e - s), "peak_speed": peak,
                     "stop_s": after[0] * dt if len(after) else np.nan})
    return rows


def form_measures(lm, times, steps, in_range, lean):
    """The six presentation measures for one performance. in_range and lean come from the step grades."""
    rows = move_measures(limb_speed(lm, times), times, steps)
    peaks = np.array([r["peak_speed"] for r in rows])
    return {"peak_at": float(np.nanmedian([r["peak_at"] for r in rows])),
            "peak_speed": float(np.nanmedian(peaks)),
            "stop_s": float(np.nanmedian([r["stop_s"] for r in rows])),
            "variation": float(np.nanstd(peaks) / np.nanmean(peaks)),
            "in_range": float(in_range), "lean": float(lean)}


def in_range_share(values_by_step, ranges, margin, margin_deg):
    """Share of the end-pose measurements (not timing) inside the elite range, with the same margin
    the step grades use. values_by_step: {step: {measure: value}}, ranges from summarise_steps."""
    n = inside = 0
    for step, values in values_by_step.items():
        for m, (count, lo, med, hi, agree) in ranges.get(step, {}).items():
            v = values.get(m)
            if not agree or m == "duration_s" or v is None or np.isnan(float(v)):
                continue
            pad = margin.get(m, margin_deg)
            n += 1
            inside += lo - pad <= float(v) <= hi + pad
    return inside / n if n else np.nan


def pointers(measures, elite, fps):
    """What is at elite level and what to work on, per category. No number.
    elite: {measure: (low, median, high)}. Returns {category: {"good": [...], "work on": [...]}}."""
    out = {cat: {"good": [], "work on": []} for cat, _ in MEASURES.values()}
    for m, (cat, better) in MEASURES.items():
        v = measures[m]
        if np.isnan(v) or (m == "stop_s" and fps < MIN_FPS_STOP):
            continue
        lo, med, hi = elite[m]
        half = max((hi - lo) / 2, 1e-9)
        worse = (med - v) / half if better == "high" else (v - med) / half
        if worse <= 0:
            out[cat]["good"].append(POINTERS[m][0])
        elif worse > WORK_ON:
            out[cat]["work on"].append(POINTERS[m][1])
    return out


def load_elite(path="references/presentation.csv"):
    import csv
    return {r["measure"]: (float(r["low"]), float(r["median"]), float(r["high"])) for r in csv.DictReader(open(path))}
