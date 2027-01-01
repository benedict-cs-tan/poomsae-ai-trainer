# Group videos: pick the athlete in each frame by jacket colour (red torso).
# A quick hack for testing. The real app should let the user click the athlete instead.
# Usage: python pick_athlete_by_color.py <video> <poses.npz> <out.npy>
import sys
import cv2
import numpy as np

video, pose_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
people = np.load(pose_path)["people"]          # (frames, max_people, 33, 3)

cap = cv2.VideoCapture(video)
track = np.full((len(people), 33, 3), np.nan)
found = 0
for i in range(len(people)):
    ok, frame = cap.read()
    if not ok:
        break
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] < 8) | (hsv[:, :, 0] > 170)) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 60)

    best, best_score = None, 0.15               # need at least 15% red pixels on the torso
    for k in range(people.shape[1]):
        p = people[i, k]
        if np.isnan(p[0, 0]):
            continue
        torso = p[[11, 12, 24, 23], :2].astype(np.int32)   # shoulders and hips
        mask = np.zeros(red.shape, np.uint8)
        cv2.fillPoly(mask, [torso], 1)
        if mask.sum() < 50:
            continue
        score = (red & (mask > 0)).sum() / mask.sum()
        if score > best_score:
            best, best_score = k, score
    if best is not None:
        track[i] = people[i, best]
        found += 1

np.save(out, track)
print(f"athlete picked in {found}/{len(people)} frames ({found / len(people):.0%})")
