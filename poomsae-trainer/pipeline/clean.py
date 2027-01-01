# Clean up MediaPipe landmarks before measuring anything.
# Found on my clips: the left and right legs swap labels for a frame or two (8.57 s and 11.31 s on
# my full Koryo, right at the left setup kick), single frames where a point jumps somewhere wrong,
# and short gaps where nobody is found (elite team clips).
import sys
import numpy as np
from measure import fill_gaps, track_people, follow_athlete

LEGS = ([23, 25, 27, 29, 31], [24, 26, 28, 30, 32])   # hip, knee, ankle, heel, toe (left, right)
ARMS = ([11, 13, 15, 17, 19, 21], [12, 14, 16, 18, 20, 22])   # shoulder, elbow, wrist, hand points


def torso_length(lm):
    """Median shoulder-to-hip distance over the clip, in pixels."""
    sho = (lm[:, 11, :2] + lm[:, 12, :2]) / 2
    hip = (lm[:, 23, :2] + lm[:, 24, :2]) / 2
    return np.nanmedian(np.linalg.norm(sho - hip, axis=1))


def fix_swaps(lm, left, right, fps, cost_per_s=3.0):
    """Undo frames where MediaPipe swaps the left and right labels of a limb.

    MediaPipe is right most of the time, but sometimes it swaps for a frame or two, and sometimes
    it decides the whole body faces the other way for a while (my full Koryo, 8.59 to 8.81 s, while
    turning into the first back stance). Comparing each frame only with the one before can lock
    onto the wrong labels, so the labels for the whole clip are chosen together:
    - keeping MediaPipe's labels is free, swapping a frame costs a little (cost_per_s torso lengths
      for each second swapped)
    - a limb jumping from one frame to the next costs how far it jumps (in torso lengths)
    The cheapest choice for the whole clip is found with the Viterbi algorithm (two states per
    frame: as MediaPipe gave it, or swapped). A real jump is never cheaper when swapped, so
    correct frames stay as they are.
    Returns the fixed landmarks and the number of frames swapped.
    """
    torso = torso_length(lm)
    raw = lm[:, left + right, :2] / torso
    swap = lm[:, right + left, :2] / torso
    move_same = np.nan_to_num(np.linalg.norm(raw[1:] - raw[:-1], axis=2).sum(axis=1))    # both frames kept (or both swapped)
    move_change = np.nan_to_num(np.linalg.norm(swap[1:] - raw[:-1], axis=2).sum(axis=1))  # one kept, one swapped
    cost_swap = cost_per_s / fps

    n = len(lm)
    total = np.array([0.0, cost_swap])          # cheapest cost so far, ending kept / swapped
    came_from = np.zeros((n, 2), dtype=int)
    for f in range(1, n):
        new = np.zeros(2)
        for state in (0, 1):
            options = [total[prev] + (move_same[f - 1] if prev == state else move_change[f - 1])
                       for prev in (0, 1)]
            came_from[f, state] = int(np.argmin(options))
            new[state] = min(options) + (cost_swap if state else 0)
        total = new

    swapped = np.zeros(n, dtype=bool)           # walk back from the cheapest end
    state = int(np.argmin(total))
    for f in range(n - 1, -1, -1):
        swapped[f] = state == 1
        state = came_from[f, state]

    lm = lm.copy()
    lm[np.ix_(swapped, left + right)] = lm[np.ix_(swapped, right + left)]
    return lm, int(swapped.sum())


def remove_spikes(lm, max_jump=0.6, half=2):
    """Remove frames where a point jumps away for one or two frames and comes back.

    Each point is compared to its median position over the 5 frames around it (half=2 each side).
    If it is more than max_jump torso lengths away, it is a spike. A median ignores up to two bad
    frames, so a two-frame glitch is caught and the good frames next to it are kept. Smooth movement,
    even a fast kick, stays close to its median.
    Found on an elite clip: the kicking leg dropped to the hip for two frames during the hold.
    Returns the landmarks with spikes set to NaN, and how many points were removed.
    """
    lm = lm.copy()
    torso = torso_length(lm)
    xy = lm[:, :, :2]
    n = len(xy)
    windows = np.stack([xy[np.clip(np.arange(n) + k, 0, n - 1)] for k in range(-half, half + 1)])
    med = np.nanmedian(windows, axis=0)
    off = np.linalg.norm(xy - med, axis=2) / torso
    spikes = np.zeros(off.shape, dtype=bool)
    spikes[~np.isnan(off)] = off[~np.isnan(off)] > max_jump
    lm[spikes] = np.nan
    return lm, int(spikes.sum())


def fill_short_gaps(lm, max_frames):
    """Fill gaps of up to max_frames frames with a straight line between the frames around them.
    Longer gaps stay empty, so nothing is made up when the athlete is really lost."""
    lm = lm.copy()
    for p in range(lm.shape[1]):
        for c in range(lm.shape[2]):
            x = lm[:, p, c]
            bad = np.isnan(x)
            if bad.all() or not bad.any():
                continue
            filled = fill_gaps(x)
            # only keep the fill inside short runs of missing frames, not at the start or end
            f = 0
            while f < len(x):
                if bad[f]:
                    g = f
                    while g < len(x) and bad[g]:
                        g += 1
                    if g - f <= max_frames and f > 0 and g < len(x):
                        x[f:g] = filled[f:g]
                    f = g
                else:
                    f += 1
            lm[:, p, c] = x
    return lm


def clean(lm, fps, max_gap_s=0.25):
    """Fix swaps, remove spikes, then fill short gaps. lm has shape (frames, 33, 3).
    Returns the cleaned landmarks and a short report of what was changed."""
    lm, legs = fix_swaps(lm, *LEGS, fps)
    lm, arms = fix_swaps(lm, *ARMS, fps)
    lm, spikes = remove_spikes(lm)
    missing = int(np.isnan(lm[:, 0, 0]).sum())
    lm = fill_short_gaps(lm, int(max_gap_s * fps))
    left = int(np.isnan(lm[:, 0, 0]).sum())
    report = {"leg_swaps": legs, "arm_swaps": arms, "spikes": spikes,
              "frames_filled": missing - left, "frames_missing": left}
    return lm, report


def load_poses(path, verbose=True, follow_s=None, start_s=None):
    """Load a poses .npz, keep each athlete in the same slot, and clean every athlete.
    For a solo athlete with a crowd behind, give follow_s: a time (s) when the athlete is the person
    nearest the camera. Only that athlete is kept, followed from there.
    start_s: frames before this time (walking on, bowing) are cut off, for clips that start early.
    Returns people (frames, max_people, 33, 3), times, video frame numbers and fps."""
    data = np.load(path)
    fps = float(data["fps"])
    if follow_s is None:
        people = track_people(data["people"])
    else:
        start = int(np.searchsorted(data["times"], follow_s))
        people = follow_athlete(data["people"], start)[:, None]
    times, frames = data["times"], data["frames"]
    if start_s is not None:
        keep = times >= start_s
        people, times, frames = people[keep], times[keep], frames[keep]
    for a in range(people.shape[1]):
        people[:, a], report = clean(people[:, a], fps)
        if verbose:
            print(f"clean-up, athlete {a + 1}: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in report.items()))
    return people, times, frames, fps


if __name__ == "__main__":
    # Usage: python pipeline/clean.py <poses.npz>   (prints what would be cleaned)
    load_poses(sys.argv[1])
