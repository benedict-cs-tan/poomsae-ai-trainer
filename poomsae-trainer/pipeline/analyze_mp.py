# Find kicks in MediaPipe landmarks, measure them, and draw each kick at its highest point.
# Usage: python analyze_mp.py <video> <poses.npz> <label> [person_track.npy]
import sys
import cv2
import numpy as np

video, pose_path, label = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(pose_path)
frames, times = d["frames"], d["times"]
if len(sys.argv) > 4:
    lm = np.load(sys.argv[4])            # one chosen person per frame, (n, 33, 3)
else:
    lm = d["people"][:, 0]               # single-person video

# MediaPipe landmark ids
L_SHO, R_SHO, L_HIP, R_HIP = 11, 12, 23, 24
L_KNEE, R_KNEE, L_ANK, R_ANK = 25, 26, 27, 28
SK = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24), (23, 24),
      (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30)]


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


xy = lm[:, :, :2]
hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
sho = (xy[:, L_SHO] + xy[:, R_SHO]) / 2
torso = np.linalg.norm(sho - hip, axis=1)
# ankle height above the hip line, in torso lengths (0 = hip height, ~1 = shoulder height)
height = {"left": (hip[:, 1] - xy[:, L_ANK, 1]) / torso,
          "right": (hip[:, 1] - xy[:, R_ANK, 1]) / torso}
legs = {"left": (L_HIP, L_KNEE, L_ANK), "right": (R_HIP, R_KNEE, R_ANK)}

kicks = []
for side in ("left", "right"):
    h = np.nan_to_num(height[side], nan=-9)
    above = h > 0.0          # foot above hip level
    i = 0
    while i < len(h):
        if above[i]:
            j = i
            while j < len(h) and above[j]:
                j += 1
            if j - i >= 2:   # ignore single-frame glitches
                peak = i + int(np.argmax(h[i:j]))
                a, b, c = legs[side]
                knee = angle(xy[peak, a], xy[peak, b], xy[peak, c])
                lean = np.degrees(np.arctan2(abs(sho[peak, 0] - hip[peak, 0]), hip[peak, 1] - sho[peak, 1]))
                kicks.append(dict(idx=peak, side=side, t=times[peak], height=h[peak],
                                  knee=knee, lean=lean, dur=(j - i) / (len(frames) / times[-1])))
            i = j
        else:
            i += 1
kicks.sort(key=lambda k: k["t"])

print(f"[{label}] {len(kicks)} kicks above hip height")
for n, k in enumerate(kicks, 1):
    print(f"  #{n:2d} t={k['t']:5.1f}s {k['side']:5s}  height={k['height']:+.2f} torso  "
          f"knee={k['knee']:3.0f}deg  torso lean={k['lean']:3.0f}deg")

cap = cv2.VideoCapture(video)
tiles = []
for n, k in enumerate(kicks, 1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[k["idx"]]))
    ok, img = cap.read()
    if not ok:
        continue
    p = xy[k["idx"]].astype(int)
    s = img.shape[0] / 1000
    th = max(2, int(3 * s))
    hy, sy = int(hip[k["idx"], 1]), int(sho[k["idx"], 1])
    cv2.line(img, (0, hy), (img.shape[1], hy), (0, 200, 255), th)
    cv2.line(img, (0, sy), (img.shape[1], sy), (255, 200, 0), th)
    for a, b in SK:
        cv2.line(img, tuple(p[a]), tuple(p[b]), (255, 120, 0), th)
    ank = L_ANK if k["side"] == "left" else R_ANK
    cv2.circle(img, tuple(p[ank]), int(10 * s), (0, 0, 255), -1)
    # crop around the athlete
    x0, x1 = np.nanmin(p[:, 0]), np.nanmax(p[:, 0])
    y0, y1 = np.nanmin(p[:, 1]), np.nanmax(p[:, 1])
    pad = int(0.5 * (y1 - y0))
    crop = img[max(0, y0 - pad):min(img.shape[0], y1 + pad // 3),
               max(0, x0 - pad):min(img.shape[1], x1 + pad)]
    crop = cv2.resize(crop, (int(crop.shape[1] * 420 / crop.shape[0]), 420))
    crop = cv2.copyMakeBorder(crop, 0, 70, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(crop, f"#{n} {k['side']} t={k['t']:.1f}s", (8, 445), 0, 0.6, (255, 255, 255), 2)
    cv2.putText(crop, f"h={k['height']:+.2f} knee={k['knee']:.0f}", (8, 475), 0, 0.6, (255, 255, 255), 2)
    tiles.append(crop)

if tiles:
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(f"out/{label}_mp_kicks.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[{label}] saved out/{label}_mp_kicks.jpg")
