# Step 2: turn keypoints into measurements, find kicks, and draw them.
# Usage: python analyze_kicks.py <video> <poses.npz> <label>
import sys
import cv2
import numpy as np

video_path, pose_path, label = sys.argv[1], sys.argv[2], sys.argv[3]
data = np.load(pose_path)
kp = data["keypoints"]          # (n_frames, 17, 3) -> x, y, confidence
frames = data["frames"]
times = data["times"]

# COCO keypoint indices
L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12
L_KNEE, R_KNEE, L_ANK, R_ANK = 13, 14, 15, 16
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def angle(a, b, c):
    """Angle at point b (degrees) formed by a-b-c."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


xy = kp[:, :, :2]
conf = kp[:, :, 2]
hip_mid = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
sho_mid = (xy[:, L_SHO] + xy[:, R_SHO]) / 2
torso = np.linalg.norm(sho_mid - hip_mid, axis=1)

# Kick height in "torso lengths" above the hip line.
# Image y grows downward, so hip_y - ankle_y is positive when the foot is above the hip.
# 0 = hip height, 1.0 = roughly shoulder height.
height_L = (hip_mid[:, 1] - xy[:, L_ANK, 1]) / torso
height_R = (hip_mid[:, 1] - xy[:, R_ANK, 1]) / torso

# ---- tracking quality ----
detected = ~np.isnan(conf[:, 0])
good_ankles = detected & (conf[:, L_ANK] > 0.5) & (conf[:, R_ANK] > 0.5)
print(f"[{label}] sampled frames: {len(frames)}")
print(f"[{label}] athlete detected: {detected.mean():.0%}")
print(f"[{label}] both ankles confident (>0.5): {good_ankles.sum() / detected.sum():.0%} of detected frames")
print(f"[{label}] frames with >1 person in view: {(data['n_people'] > 1).mean():.0%}")

# ---- find kicks: foot clearly above hip, keep the highest frame of each kick ----
kicks = []
for side, h, hip, knee, ank in [("left", height_L, L_HIP, L_KNEE, L_ANK),
                                ("right", height_R, R_HIP, R_KNEE, R_ANK)]:
    above = (h > 0.3) & (conf[:, ank] > 0.3)
    i = 0
    while i < len(h):
        if above[i]:
            j = i
            while j < len(h) and above[j]:
                j += 1
            peak = i + int(np.nanargmax(h[i:j]))
            knee_angle = angle(xy[peak, hip], xy[peak, knee], xy[peak, ank])
            kicks.append(dict(idx=peak, side=side, height=h[peak], knee=knee_angle,
                              conf=conf[peak, ank], t=times[peak]))
            i = j
        else:
            i += 1
kicks.sort(key=lambda k: k["t"])

print(f"[{label}] kicks found: {len(kicks)}")
for k in kicks:
    print(f"   t={k['t']:5.1f}s  {k['side']:5s} leg  height={k['height']:.2f} torso  "
          f"knee={k['knee']:.0f} deg  ankle conf={k['conf']:.2f}")

# ---- draw each kick peak ----
cap = cv2.VideoCapture(video_path)
tiles = []
for n, k in enumerate(kicks):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[k["idx"]]))
    ok, img = cap.read()
    if not ok:
        continue
    p = xy[k["idx"]]
    c = conf[k["idx"]]
    scale = img.shape[0] / 720
    thick = max(2, int(3 * scale))

    # reference lines: hip height and shoulder height
    hip_y, sho_y = int(hip_mid[k["idx"], 1]), int(sho_mid[k["idx"], 1])
    cv2.line(img, (0, hip_y), (img.shape[1], hip_y), (0, 200, 255), thick)
    cv2.line(img, (0, sho_y), (img.shape[1], sho_y), (255, 200, 0), thick)
    cv2.putText(img, "hip", (10, hip_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 200, 255), thick)
    cv2.putText(img, "shoulder", (10, sho_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 200, 0), thick)

    for a, b in SKELETON:
        if c[a] > 0.3 and c[b] > 0.3:
            cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (80, 255, 80), thick)
    kick_ank = L_ANK if k["side"] == "left" else R_ANK
    for j in range(17):
        if c[j] > 0.3:
            color = (0, 0, 255) if j == kick_ank else (255, 255, 255)
            cv2.circle(img, tuple(p[j].astype(int)), int(6 * scale) if j == kick_ank else int(4 * scale), color, -1)

    text = f"{k['side']} kick  height {k['height']:.2f}  knee {k['knee']:.0f}deg  t={k['t']:.1f}s"
    cv2.rectangle(img, (0, img.shape[0] - int(45 * scale)), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, text, (10, img.shape[0] - int(14 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.75 * scale, (255, 255, 255), thick)
    tiles.append(cv2.resize(img, (int(img.shape[1] * 480 / img.shape[0]), 480)))

if tiles:
    cols = 3 if tiles[0].shape[1] < 600 else 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(f"out/{label}_kicks.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[{label}] saved out/{label}_kicks.jpg")
