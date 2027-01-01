# How long is each high kick held at full extension?
# A kick counts as "held" while the knee is locked (>= 165 deg) and the foot
# stays near its peak height (>= 85% of the peak).
# Usage: python measure_hold.py <poses.npz>
import sys
import numpy as np

LOCK_DEG = 165
NEAR_PEAK = 0.85

data = np.load(sys.argv[1])
lm = data["people"][:, 0]
t = data["times"]
dt = np.median(np.diff(t))

hip = (lm[:, 23, :2] + lm[:, 24, :2]) / 2
sho = (lm[:, 11, :2] + lm[:, 12, :2]) / 2
torso = np.linalg.norm(sho - hip, axis=1)


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


# (name, side, rough time of the kick in seconds) for the Oct 3 Koryo clip
kicks = [("double side kick, right", "R", 6.5), ("double side kick, left", "L", 11.6),
         ("side kick, left", "L", 28.7), ("side kick, right", "R", 36.4)]

for name, side, rough_t in kicks:
    if side == "R":
        ank, other, hp, kn = 28, 27, 24, 26
    else:
        ank, other, hp, kn = 27, 28, 23, 25
    lift = (lm[:, other, 1] - lm[:, ank, 1]) / torso      # foot height above standing foot
    knee = angle(lm[:, hp, :2], lm[:, kn, :2], lm[:, ank, :2])

    window = np.where(np.abs(t - rough_t) < 0.8)[0]
    peak = window[np.argmax(lift[window])]
    held = (knee >= LOCK_DEG) & (lift >= NEAR_PEAK * lift[peak])

    start = end = peak
    while start > 0 and held[start - 1]:
        start -= 1
    while end < len(t) - 1 and held[end + 1]:
        end += 1
    hold = (end - start + 1) * dt if held[peak] else 0
    print(f"{name}: hold {hold:.2f}s ({t[start]:.2f}-{t[end]:.2f}s), peak lift {lift[peak]:.2f}")
