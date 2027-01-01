# Draw the four phases of each double side kick: chamber, low kick, rechamber, high kick.
import cv2, numpy as np
d = np.load("poses/mp_oct3b.npz"); lm = d["people"][:, 0]; frames = list(d["frames"])
SK = [(11,13),(13,15),(12,14),(14,16),(11,12),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,31),(28,32),(27,29),(28,30)]
hip = (lm[:,23,:2] + lm[:,24,:2]) / 2; sho = (lm[:,11,:2] + lm[:,12,:2]) / 2
torso = np.linalg.norm(sho - hip, axis=1)

def knee_angle(i, hp, kn, an):
    a, b, c = lm[i, hp, :2], lm[i, kn, :2], lm[i, an, :2]
    v1, v2 = a - b, c - b
    return np.degrees(np.arccos(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)))

kicks = {"Right double side kick": ([350, 356, 368, 376], (24, 26, 28), 27),
         "Left double side kick":  ([672, 678, 680, 690, 696], (23, 25, 27), 28)}
names = {"Right double side kick": ["chamber", "low kick", "rechamber", "high kick"],
         "Left double side kick": ["chamber", "foot dips", "low kick", "rechamber", "high kick"]}
cap = cv2.VideoCapture("videos/oct3b.mp4")
rows = []
for title, (fids, (hp, kn, an), other) in kicks.items():
    tiles = []
    for name, fid in zip(names[title], fids):
        i = frames.index(fid)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid); ok, img = cap.read()
        p = lm[i, :, :2].astype(int)
        for a, b in SK: cv2.line(img, tuple(p[a]), tuple(p[b]), (255, 120, 0), 4)
        cv2.circle(img, tuple(p[an]), 12, (0, 0, 255), -1)
        lift = (lm[i, other, 1] - lm[i, an, 1]) / torso[i]
        x0, x1, y0, y1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
        crop = img[max(0, y0-120):y1+60, max(0, x0-200):x1+200]
        crop = cv2.resize(crop, (int(crop.shape[1] * 420 / crop.shape[0]), 420))
        crop = cv2.copyMakeBorder(crop, 0, 70, 0, 0, cv2.BORDER_CONSTANT, value=(0,0,0))
        cv2.putText(crop, name, (8, 448), 0, 0.75, (255,255,255), 2)
        cv2.putText(crop, f"knee {knee_angle(i, hp, kn, an):.0f}deg  lift {lift:+.2f}", (8, 480), 0, 0.6, (255,255,255), 2)
        tiles.append(crop)
    row = np.hstack(tiles)
    bar = np.full((50, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 36), 0, 1.0, (0,0,0), 2)
    rows.append(np.vstack([bar, row]))
w = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 10, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255,255,255)) for r in rows]
cv2.imwrite("out/koryo_double_side_kick.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
