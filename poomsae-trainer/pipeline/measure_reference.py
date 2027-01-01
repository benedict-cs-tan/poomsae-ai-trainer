# Measure the double side kicks of every athlete in an elite reference clip:
# lockout, height, hold, and the timing and rhythm of the two kicks.
# Usage: python pipeline/measure_reference.py <poses.npz> <clip name> [video] [out.csv]
# Adds one row per kick to references/references.csv, or to out.csv if given (rerunning a clip
# replaces its rows). With the video, it also draws each kick in out/refs/ to check by eye.
# I also run it on my own clips with a different out.csv, so my kicks are measured the same way.
import csv
import os
import sys
import numpy as np
import yaml
from clean import load_poses
from measure import leg_signals, find_kicks, find_double_kick, kick_timing, track_people
from draw_double_kick import draw_double_kick

pose_path, clip = sys.argv[1], sys.argv[2]
video = sys.argv[3] if len(sys.argv) > 3 else None
CSV = sys.argv[4] if len(sys.argv) > 4 else "references/references.csv"
lock_deg = yaml.safe_load(open("rules.yaml"))["koryo"]["double_side_kick"]["knee_lockout_deg"]

data = np.load(pose_path)
people = load_poses(pose_path)[0]      # each athlete tracked and cleaned (clean.py)
times, frames, fps = data["times"], data["frames"], float(data["fps"])
os.makedirs("out/refs", exist_ok=True)

rows = []
for a in range(people.shape[1]):
    lm = people[:, a]
    found = np.mean(~np.isnan(lm[:, 0, 0]))
    print(f"athlete {a + 1} (from the left): found in {found:.0%} of frames")
    for side in ("right", "left"):
        knee, lift = leg_signals(lm, side)
        pair = find_double_kick(find_kicks(knee, times), lift, times)
        if pair is None:
            print(f"  {side}: no double side kick found")
            continue
        row = {"clip": clip, "athlete": a + 1, "leg": side, "fps": round(fps, 2), "found": round(found, 2)}
        for name, value in kick_timing(knee, lift, times, pair[0], pair[1], lock_deg).items():
            row[name] = round(float(value), 3)
        rows.append(row)
        print(f"  {side}: setup {row['setup_peak_s']}s, high {row['high_peak_s']}s, knee {row['knee_deg']:.0f} deg, "
              f"hold {row['hold_s']}s, gap {row['gap_s']}s, rechamber {row['rechamber_deg']:.0f} deg")
        if video:
            draw_double_kick(video, lm, times, frames, knee, lift, pair, side, f"out/refs/{clip}_athlete{a + 1}_{side}.jpg")

# keep the other clips' rows, replace this clip's
old = []
if os.path.exists(CSV):
    old = [r for r in csv.DictReader(open(CSV)) if r["clip"] != clip]
all_rows = old + rows
if all_rows:
    with open(CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[-1].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"{len(rows)} kicks from {clip} -> {CSV}")
