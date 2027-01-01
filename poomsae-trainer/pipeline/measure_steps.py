# Measure every step of the form: how long it takes, and the angles of the pose it ends in.
# Run on the elite clips to build the elite range for each step (references/steps.csv),
# and on my own video to compare.
# Usage: python pipeline/measure_steps.py <poses.npz> <video> <clip name> [out.csv] [follow from (s)]
#    or: python pipeline/measure_steps.py all     (every clip in references/clips.yaml)
import csv
import os
import sys
import numpy as np
import yaml
from audio import loudness
from clean import load_poses
from measure import joint_angle, label_steps

SIDES = {"left": (11, 13, 15, 23, 25, 27), "right": (12, 14, 16, 24, 26, 28)}  # shoulder, elbow, wrist, hip, knee, ankle
MEASURES = ["duration_s", "left_knee", "right_knee", "left_hip", "right_hip", "left_elbow", "right_elbow",
            "left_shoulder", "right_shoulder", "trunk_lean", "stance"]


def end_pose(lm, end, fps, hold_s=0.15):
    """Angles (degrees) of the pose a step ends in, as the median over the last hold_s before it ends.
    hip = thigh against torso, shoulder = upper arm against torso, trunk_lean = torso from upright,
    stance = how far apart the ankles are across the picture, in torso lengths."""
    xy = lm[max(0, end - int(hold_s * fps)):end + 1, :, :2]
    pose = {}
    for side, (sho, elb, wri, hip, kne, ank) in SIDES.items():
        pose[f"{side}_knee"] = joint_angle(xy[:, hip], xy[:, kne], xy[:, ank])
        pose[f"{side}_hip"] = joint_angle(xy[:, sho], xy[:, hip], xy[:, kne])
        pose[f"{side}_elbow"] = joint_angle(xy[:, sho], xy[:, elb], xy[:, wri])
        pose[f"{side}_shoulder"] = joint_angle(xy[:, hip], xy[:, sho], xy[:, elb])
    torso = (xy[:, 11] + xy[:, 12]) / 2 - (xy[:, 23] + xy[:, 24]) / 2      # hips to shoulders
    length = np.linalg.norm(torso, axis=1)
    pose["trunk_lean"] = np.degrees(np.arccos(np.clip(-torso[:, 1] / length, -1, 1)))   # image y grows down
    pose["stance"] = np.abs(xy[:, 27, 0] - xy[:, 28, 0]) / length
    return {k: float(np.nanmedian(v)) for k, v in pose.items()}


def step_rows(lm, times, steps, fps):
    """One row per step: when it ends, how long it took, and its end pose."""
    rows = []
    for n, (name, s, e) in enumerate(steps, 1):
        row = {"step": n, "name": name, "end_s": round(float(times[e]), 3),
               "duration_s": round(float(times[e] - times[s]), 3)}
        row.update({k: round(v, 2) for k, v in end_pose(lm, e, fps).items()})
        rows.append(row)
    return rows


def measure_clip(pose_path, video, clip, sequence, snaps, follow_s=None, start_s=None):
    """Label and measure every step for every athlete in one clip. Returns the rows."""
    people, times, _, fps = load_poses(pose_path, verbose=False, follow_s=follow_s, start_s=start_s)
    db = loudness(video)
    rows = []
    for a in range(people.shape[1]):
        steps = label_steps(people[:, a], times, sequence, db, snaps)
        for row in step_rows(people[:, a], times, steps, fps):
            rows.append(dict({"clip": clip, "athlete": a + 1}, **row))
    return rows


def save_rows(rows, out):
    """Replace these clips' rows in the csv, keep the others."""
    clips = {r["clip"] for r in rows}
    old = [r for r in csv.DictReader(open(out))] if os.path.exists(out) else []
    keep = [r for r in old if r["clip"] not in clips]
    fields = ["clip", "athlete", "step", "name", "end_s"] + MEASURES
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep + rows)


if __name__ == "__main__":
    # python pipeline/measure_steps.py all   measures every clip in references/clips.yaml
    koryo = yaml.safe_load(open("rules.yaml"))["koryo"]
    sequence, snaps = koryo["sequence"], koryo.get("snaps", [])
    if sys.argv[1] == "all":
        out = "references/steps.csv"
        for clip, info in yaml.safe_load(open("references/clips.yaml", encoding="utf-8")).items():
            video = f"references/koryo elite {clip[len('elite'):]}.mp4"     # the original clip, for its sound
            rows = measure_clip(info["poses"], video, clip, sequence, snaps, info.get("follow"), info.get("start"))
            save_rows(rows, out)
            print(f"{clip}: {len(rows)} steps measured")
    else:
        pose_path, video, clip = sys.argv[1], sys.argv[2], sys.argv[3]
        out = sys.argv[4] if len(sys.argv) > 4 else "references/steps.csv"
        follow_s = float(sys.argv[5]) if len(sys.argv) > 5 else None     # solo athlete with a crowd behind
        rows = measure_clip(pose_path, video, clip, sequence, snaps, follow_s)
        save_rows(rows, out)
        print(f"{clip}: {len(rows)} steps measured, saved to {out}")
