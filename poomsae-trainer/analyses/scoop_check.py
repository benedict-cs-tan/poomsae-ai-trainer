# Taegeuk 8 scoop check: does the left fist drop below its ready-stance height
# before rising into the first double fist block?
# Heights are in torso lengths above the hip line (bigger = higher).
# Usage: python scoop_check.py <poses.npz> <ready_start_s> <ready_end_s> <block_start_s> <block_end_s>
import sys
import numpy as np

data = np.load(sys.argv[1])
ready_start, ready_end, block_start, block_end = [float(x) for x in sys.argv[2:6]]
lm = data["people"][:, 0]
t = data["times"]

hip = (lm[:, 23, :2] + lm[:, 24, :2]) / 2
sho = (lm[:, 11, :2] + lm[:, 12, :2]) / 2
torso = np.linalg.norm(sho - hip, axis=1)
left_fist = (hip[:, 1] - lm[:, 15, 1]) / torso      # landmark 15 = left wrist

ready = (t >= ready_start) & (t <= ready_end)
block = (t >= block_start) & (t <= block_end)
ready_height = np.median(left_fist[ready])
lowest = left_fist[block].min()
lowest_t = t[block][np.argmin(left_fist[block])]

print(f"left fist in ready stance: {ready_height:+.2f}")
print(f"lowest point in the chamber: {lowest:+.2f} at {lowest_t:.2f}s")
if lowest < ready_height - 0.05:
    print(f"SCOOP: fist dropped {ready_height - lowest:.2f} torso lengths below ready height")
else:
    print("no scoop")
