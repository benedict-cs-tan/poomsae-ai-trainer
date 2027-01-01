# Second pass for an athlete who is small in the frame (far side of the mat, in a wide shot).
# The first pass (extract_mediapipe.py) finds the athlete in only some frames. Their path is filled
# in between those frames, and MediaPipe runs again on a zoomed-in box that follows the path.
# The box also cuts out the crowd and the heads in front of the camera.
# Usage: python pipeline/extract_crop.py <video> <first pass.npz> <follow from (s)> <out.npz> [start (s)]
# start: ignore the first pass before this time (walking on, bowing), so the path is not built from spectators.
import sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from measure import follow_athlete

BOX = 5.0      # box side in torso lengths: room for arms overhead and a side kick


def rolling_median(x, n):
    half = n // 2
    return np.array([np.median(x[max(0, i - half):i + half + 1]) for i in range(len(x))])


def athlete_path(lm, fps):
    """Hip centre (x, y) and torso length in every frame. Frames where the athlete was not found
    are filled in on a straight line between the frames either side, and held at the ends.
    Smoothed so the box does not jitter."""
    hip = (lm[:, 23, :2] + lm[:, 24, :2]) / 2
    sho = (lm[:, 11, :2] + lm[:, 12, :2]) / 2
    torso = np.linalg.norm(sho - hip, axis=1)
    found = ~np.isnan(hip[:, 0])
    i = np.arange(len(lm))
    x = np.interp(i, i[found], hip[found, 0])
    y = np.interp(i, i[found], hip[found, 1])
    size = np.interp(i, i[found], torso[found])
    n = max(3, int(0.3 * fps))
    return rolling_median(x, n), rolling_median(y, n), rolling_median(size, int(2 * fps))


def crop_box(x, y, torso, w, h):
    """Square box around the athlete, kept inside the frame. Returns (left, top, side)."""
    side = int(min(BOX * torso, w, h))
    left = int(np.clip(x - side / 2, 0, w - side))
    top = int(np.clip(y + 0.25 * torso - side / 2, 0, h - side))    # hips are a bit above the middle of the body
    return left, top, side


if __name__ == "__main__":
    video, first, follow_s, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    data = np.load(first)
    times, fps = data["times"], float(data["fps"])
    first_pass = data["people"].copy()
    if len(sys.argv) > 5:
        first_pass[times < float(sys.argv[5])] = np.nan
    lm = follow_athlete(first_pass, int(np.searchsorted(times, follow_s)))
    xs, ys, sizes = athlete_path(lm, fps)

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/pose_landmarker_heavy.task"),
        running_mode=vision.RunningMode.VIDEO, num_poses=2)
    landmarker = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(video)
    people = np.full((len(times), 1, 33, 3), np.nan)
    world = np.full((len(times), 1, 33, 3), np.nan)       # MediaPipe's 3D guess, in metres around the hips
    for k, f in enumerate(data["frames"]):     # the first pass used every frame, so read them in order
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        left, top, side = crop_box(xs[k], ys[k], sizes[k], w, h)
        rgb = cv2.cvtColor(frame[top:top + side, left:left + side], cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                          int(f * 1000 / fps))
        # if two people are in the box, keep the one whose hips are nearest the path
        best, best_d = None, np.inf
        for lms, wlms in zip(res.pose_landmarks, res.pose_world_landmarks):
            p = np.array([[left + l.x * side, top + l.y * side, l.visibility] for l in lms])
            d = np.hypot((p[23, 0] + p[24, 0]) / 2 - xs[k], (p[23, 1] + p[24, 1]) / 2 - ys[k])
            if d < best_d:
                best, best_d, best_3d = p, d, [[l.x, l.y, l.z] for l in wlms]
        if best is not None and best_d < sizes[k]:
            people[k, 0] = best
            world[k, 0] = best_3d
    landmarker.close()
    np.savez(out, frames=data["frames"], times=times, people=people, world=world, fps=fps)
    found = ~np.isnan(people[:, 0, 23, 0])
    print(f"{video}: athlete found in {found.mean() * 100:.0f}% of frames (first pass "
          f"{(~np.isnan(lm[:, 23, 0])).mean() * 100:.0f}%) -> {out}")
