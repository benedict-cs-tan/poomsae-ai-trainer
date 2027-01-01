# Draw the double side kick at the moments the tool found: setup kick, rechamber, high kick, end.
# Use it to check by eye that the timestamps are right.
# Usage: python pipeline/draw_double_kick.py <video> <poses.npz> <left|right> <out.jpg>
import sys
import cv2
import numpy as np
from clean import load_poses
from measure import LEGS, leg_signals, find_kicks, find_double_kick

SK = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24), (23, 24),
      (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30)]


def draw_double_kick(video, lm, times, frames, knee, lift, pair, side, out):
    """Save one image with the four moments of the double side kick side by side."""
    setup, high = pair
    moments = [("setup kick", setup["peak"]), ("rechamber", setup["end"]),
               ("high kick", high["peak"]), ("end", high["end"])]

    kick_leg = [LEGS[side][0], LEGS[side][1], LEGS[side][2]]
    cap = cv2.VideoCapture(video)
    tiles = []
    for name, i in moments:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[i]))
        ok, img = cap.read()
        p = np.nan_to_num(lm[i, :, :2]).astype(int)   # missing points become 0 instead of crashing
        for a, b in SK:
            colour = (0, 220, 255) if a in kick_leg and b in kick_leg else (255, 120, 0)
            cv2.line(img, tuple(p[a]), tuple(p[b]), colour, 3)

        # crop around the athlete
        x0, x1, y0, y1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
        pad = int(0.25 * (y1 - y0))
        crop = img[max(0, y0 - pad):min(img.shape[0], y1 + pad), max(0, x0 - pad):min(img.shape[1], x1 + pad)]
        crop = cv2.resize(crop, (int(crop.shape[1] * 400 / crop.shape[0]), 400))
        crop = cv2.copyMakeBorder(crop, 0, 70, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(crop, f"{name}  {times[i]:.2f}s", (8, 428), 0, 0.6, (255, 255, 255), 2)
        cv2.putText(crop, f"knee {knee[i]:.0f}  height {lift[i]:.2f}", (8, 458), 0, 0.55, (255, 255, 255), 1)
        tiles.append(crop)

    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    cv2.imwrite(out, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"saved {out}")


if __name__ == "__main__":
    video, pose_path, side, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    data = np.load(pose_path)
    lm, times, frames = load_poses(pose_path)[0][:, 0], data["times"], data["frames"]
    knee, lift = leg_signals(lm, side)
    pair = find_double_kick(find_kicks(knee, times), lift, times)
    if pair is None:
        sys.exit(f"No double side kick found on the {side} leg")
    draw_double_kick(video, lm, times, frames, knee, lift, pair, side, out)
