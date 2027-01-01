# Measurements for the Koryo double side kick, from MediaPipe landmarks.
# Every function takes plain numpy arrays so it can be tested without a video.
import numpy as np
from audio import loudest, loud_sounds
from scipy.signal import find_peaks

# MediaPipe landmark ids: hip, knee, ankle of the kicking leg, then the standing ankle
LEGS = {"right": (24, 26, 28, 27), "left": (23, 25, 27, 28)}
L_SHO, R_SHO, L_HIP, R_HIP = 11, 12, 23, 24


def joint_angle(a, b, c):
    """Angle at point b (degrees) for arrays of points with shape (frames, 2)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def fill_gaps(x):
    """Fill missing values (NaN) by drawing a straight line between the frames around them."""
    x = np.array(x, dtype=float)
    bad = np.isnan(x)
    if bad.all():
        return x
    idx = np.arange(len(x))
    x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def smooth(x, n=3):
    """Moving average over n frames to remove jitter."""
    pad = n // 2
    padded = np.pad(x, pad, mode="edge")
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def leg_signals(lm, side):
    """Knee angle and foot lift per frame for one leg.

    lm has shape (frames, 33, 3): x pixel, y pixel, visibility.
    Lift is how high the kicking foot is above the standing foot, in torso lengths.
    """
    hp, kn, an, other = LEGS[side]
    xy = lm[:, :, :2]
    knee = joint_angle(xy[:, hp], xy[:, kn], xy[:, an])

    hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    sho = (xy[:, L_SHO] + xy[:, R_SHO]) / 2
    torso = np.linalg.norm(sho - hip, axis=1)
    lift = (xy[:, other, 1] - xy[:, an, 1]) / torso   # image y grows downwards

    return smooth(fill_gaps(knee)), smooth(fill_gaps(lift))


def find_kicks(knee, times, min_knee=140, min_dip=30, max_side_s=0.6):
    """Find each time the knee straightens, as a peak in the knee angle.

    A peak only counts if the knee bends by at least min_dip degrees on both sides of it.
    This stops small wobbles while holding a kick from counting as a second kick.
    Start and end are the most bent knee before and after the peak (the chamber and rechamber).
    Returns a list of dicts with frame indexes for start, peak and end.
    """
    peaks, _ = find_peaks(knee, height=min_knee, prominence=min_dip)
    dt = np.median(np.diff(times))
    side = int(max_side_s / dt)

    kicks = []
    for n, p in enumerate(peaks):
        left_limit = peaks[n - 1] if n > 0 else max(0, p - side)
        right_limit = peaks[n + 1] if n < len(peaks) - 1 else min(len(knee) - 1, p + side)
        start = left_limit + int(np.argmin(knee[left_limit:p + 1]))
        end = p + int(np.argmin(knee[p:right_limit + 1]))
        kicks.append({"start": start, "peak": p, "end": end})
    return kicks


def find_double_kick(kicks, lift, times, max_gap_s=1.0, min_high_lift=1.0):
    """Koryo's double side kick: a setup kick, then a high kick on the same leg within max_gap_s.

    The high kick is easy to spot because the foot is well above the standing foot.
    The setup kick is the knee straightening just before it, however low the foot is.
    Returns (setup, high) or None.
    """
    for k1, k2 in zip(kicks, kicks[1:]):
        close = times[k2["peak"]] - times[k1["peak"]] <= max_gap_s
        high = lift[k2["peak"]] >= min_high_lift and lift[k2["peak"]] > lift[k1["peak"]]
        if close and high:
            return k1, k2
    return None


def hold_span(knee, lift, peak, lock_deg=165, near_peak=0.85):
    """First and last frame of the hold: knee locked out (>= lock_deg) and foot near its peak height.
    Returns None if the kick is not locked out at its peak."""
    held = (knee >= lock_deg) & (lift >= near_peak * lift[peak])
    if not held[peak]:
        return None
    start = end = peak
    while start > 0 and held[start - 1]:
        start -= 1
    while end < len(knee) - 1 and held[end + 1]:
        end += 1
    return start, end


def hold_time(knee, lift, peak, dt, lock_deg=165, near_peak=0.85):
    """Seconds the kick stays locked out with the foot near its peak height."""
    span = hold_span(knee, lift, peak, lock_deg, near_peak)
    return 0.0 if span is None else (span[1] - span[0] + 1) * dt


def kick_timing(knee, lift, times, setup, high, lock_deg=165, pause_deg=10):
    """Timing, flow and rhythm of one double side kick. Times are in seconds.

    gap: setup kick peak to the high kick locking out (the rhythm of the two kicks). The lockout is used,
         not the high kick's peak, because the knee is nearly flat during the hold and its biggest
         angle can fall anywhere in it
    high lock: when the high kick locks out
    rechamber pause: how long the knee stays within pause_deg of its most bent point between the kicks
    extend: rechamber to lockout of the high kick, and the fastest knee straightening on the way
    hold: lockout held at height. retract: end of the hold to the rechamber after the high kick
    """
    dt = np.median(np.diff(times))
    re = setup["end"]   # most bent knee between the two kicks
    near = knee <= knee[re] + pause_deg
    a = b = re
    while a > setup["peak"] and near[a - 1]:
        a -= 1
    while b < high["peak"] and near[b + 1]:
        b += 1
    span = hold_span(knee, lift, high["peak"], lock_deg)
    lock_start, lock_end = span if span else (high["peak"], high["peak"])
    return {
        "setup_peak_s": times[setup["peak"]],
        "high_peak_s": times[high["peak"]],
        "high_lock_s": times[lock_start],
        "gap_s": times[lock_start] - times[setup["peak"]],
        "setup_knee_deg": knee[setup["peak"]],
        "rechamber_deg": knee[re],
        "rechamber_pause_s": (b - a + 1) * dt,
        "extend_s": times[lock_start] - times[re],
        "extend_speed_dps": np.max(np.diff(knee[re:high["peak"] + 1])) / dt,
        "knee_deg": knee[high["peak"]],
        "height": lift[high["peak"]],
        "hold_s": 0.0 if span is None else (lock_end - lock_start + 1) * dt,
        "retract_s": times[high["end"]] - times[lock_end],
    }


MOVING_POINTS = [13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # elbows, wrists, hips, knees, ankles


def body_speed(lm, times):
    """How fast the body is moving, in torso lengths per second. The dips are the pauses between movements.

    Uses the mean speed of the elbows, wrists, hips, knees and ankles, so a punch counts as moving
    even when the feet stay still.
    Points are measured from the middle of the hips and scaled by the torso length in that frame, so
    the camera panning or zooming does not count as moving. On my full Koryo the camera zooms in at
    55 s, and before this change that zoom looked like an extra movement.
    """
    xy = lm[:, :, :2]
    hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    sho = (xy[:, L_SHO] + xy[:, R_SHO]) / 2
    dt = np.median(np.diff(times))
    torso = smooth(fill_gaps(np.linalg.norm(sho - hip, axis=1)), max(3, int(0.5 / dt) // 2 * 2 + 1))
    body = (xy[:, MOVING_POINTS] - hip[:, None]) / torso[:, None, None]
    step = np.linalg.norm(np.diff(body, axis=0), axis=2)
    speed = np.nanmean(step, axis=1) / np.diff(times)
    speed = np.append(speed, speed[-1])
    n = max(3, int(0.15 / dt) // 2 * 2 + 1)   # smooth over about 0.15 s (odd number of frames)
    return smooth(fill_gaps(speed), n)


def pauses(speed, start, end, min_gap, min_drop=0.5):
    """Frames between start and end where the body clearly stops: dips in body speed at least
    min_drop torso lengths/s below the motion around them, and at least min_gap frames apart.
    Small ripples inside one pause are not counted twice."""
    dips, _ = find_peaks(-speed[start:end], prominence=min_drop, distance=max(1, min_gap))
    return [int(start + d) for d in dips]


def deepest_pauses(speed, start, end, n, min_gap=18):
    """The n lowest pauses in body speed between two frames, in time order.
    If there are not enough pauses, the stretch is split evenly instead."""
    if n <= 0:
        return []
    dips = sorted(pauses(speed, start, end, min_gap), key=lambda d: speed[d])[:n]
    if len(dips) < n:
        return [int(x) for x in np.linspace(start, end, n + 2)[1:-1]]
    return sorted(dips)


def landing(lift, after, floor=0.2):
    """First frame after a kick where the kicking foot is back near the floor."""
    for i in range(after, len(lift)):
        if lift[i] < floor:
            return i
    return len(lift) - 1


def find_single_kick(knee, lift, times, start, end, min_lift=1.0):
    """The kick on one leg between two frames where the foot goes highest.
    A high cutoff does not work: a kick filmed from behind barely lifts the foot in the picture
    (1.15 torso lengths on my front kick at 23.45 s), and in a deep stance the back foot already
    looks higher than the front one (1.41). So min_lift only drops knee straightening with the
    foot on the floor."""
    kicks = [k for k in find_kicks(knee, times) if start <= k["start"] and k["peak"] <= end
             and np.nanmax(lift[k["start"]:k["end"] + 1]) >= min_lift]
    if not kicks:
        return None
    return max(kicks, key=lambda k: np.nanmax(lift[k["start"]:k["end"] + 1]))


def slow_runs(slow):
    """[(first frame, last frame)] of each run of True in a list."""
    runs, i = [], 0
    while i < len(slow):
        if slow[i]:
            j = i
            while j + 1 < len(slow) and slow[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def slow_stretch(speed, times, start, end, max_speed=None, min_s=3.0, max_gap_s=1.2):
    """The longest stretch starting between two frames where the body keeps moving slowly
    (speed averaged over 0.5 s stays under max_speed), like Koryo's 8-count hammer fist strike.
    By default max_speed is 0.7 times this athlete's median speed. A fixed number failed on the
    elite team clip, where the athletes are small in the frame and the speed is noisier. Across my
    video and six elite athletes, the slow strike runs at 25 to 37% of the median speed.
    Some athletes open their arms faster partway through, which splits the strike in two. A fast
    gap of up to max_gap_s between two slow runs of at least 1 s each is counted as slow.
    Returns (start frame, end frame), or None if nothing lasts min_s."""
    if max_speed is None:
        max_speed = 0.7 * np.nanmedian(speed)
    dt = np.median(np.diff(times))
    n = max(1, int(0.5 / dt))
    avg = np.convolve(np.nan_to_num(speed, nan=99), np.ones(n) / n, mode="same")
    slow = avg < max_speed
    runs = [r for r in slow_runs(slow) if (r[1] - r[0]) * dt >= 1.0]
    for (_, a), (b, _) in zip(runs, runs[1:]):
        if (b - a) * dt <= max_gap_s:
            slow[a:b] = True
    best, i = None, start
    while i < len(slow):
        if slow[i] and i <= end:
            j = i
            while j + 1 < len(slow) and slow[j + 1]:
                j += 1
            if (j - i) * dt >= min_s and (best is None or j - i > best[1] - best[0]):
                best = (i, j)
            i = j + 1
        else:
            i += 1
    return best


def find_anchors(lm, times, sequence, anchors, db=None, snaps=(), max_s=1.5):
    """Add the single kicks, the slow movement, the kihaps and the snaps to anchors
    ({position: (start, end)}).
    db is the loudness of the sound (audio.loudness). Without it, kihaps and snaps are skipped.
    snaps are the names of steps that end with a loud snap of the uniform (rules.yaml).

    Works through the form in order. Each one is searched for after the anchor before it, in a
    window of max_s per step between them, so a kick is never taken from the wrong part of the form.
    Snaps are searched last, and never past the next anchor, because a kihap can be only a little
    louder than a snap (elite clip 2).
    A sound only says where its step ends, so its start is None and is found from the pauses.
    """
    dt = np.median(np.diff(times))
    speed = body_speed(lm, times)
    moving = 0.5 * np.nanmedian(speed)
    anchors = dict(anchors)
    for snap_pass in (False, True):
        prev_i, prev_end = -1, 0
        for i, name in enumerate(sequence):
            if i in anchors:
                prev_i, prev_end = i, anchors[i][1]
                continue
            if (name in snaps and "kihap" not in name) != snap_pass:
                continue
            window = (prev_end, min(len(times) - 1, prev_end + int((i - prev_i) * max_s / dt)))
            limit = len(times) - 1               # a snap never goes past the next anchor
            if snap_pass:
                later = [anchors[j] for j in sorted(anchors) if j > i]
                if later:
                    s, e = later[0]
                    limit = s if s is not None else e - int(0.5 / dt)
                    window = (window[0], min(window[1], limit))
            found = None
            if name.startswith(("front kick", "side kick")):
                side = "left" if "(left)" in name else "right"
                knee, lift = leg_signals(lm, side)
                kick = find_single_kick(knee, lift, times, *window)
                if kick:
                    found = (kick["start"], min(landing(lift, kick["peak"]), kick["end"] + int(0.5 / dt)))
            elif name.startswith("slow"):
                found = slow_stretch(speed, times, *window)
            elif db is not None and ("kihap" in name or name in snaps):
                # a kihap stands out by 22 dB in my quiet gym but only 6 to 8 dB in a loud arena,
                # so it must also come with a strike: the body was moving just before the sound.
                # (On elite clip 1 a sound after the form, standing still, was louder than the kihap.)
                # (from 0.25 s after the step before ends, so its own sound is not used twice,
                # and 0.5 s past the window, since the sound can come just as a step ends)
                sounds = loud_sounds(db, times[window[0]] + 0.25, min(times[window[1]] + 0.5, times[limit]),
                                     6 if "kihap" in name else 8)
                for k in sounds:
                    f = int(np.searchsorted(times, k - 0.1))
                    before = speed[max(0, f - int(0.3 / dt)):f + 1]
                    if len(before) and np.nanmean(before) > moving:
                        break
                else:
                    f = None
                if f is not None:
                    # the step ends at the first stop after the sound (searched from 0.5 s before,
                    # so a stop right at the sound is still seen as a dip)
                    near = pauses(speed, max(0, f - int(0.5 / dt)), min(len(times) - 1, f + int(0.7 / dt)), int(0.3 / dt))
                    after = [p for p in near if p >= f]
                    found = (None, after[0] if after else f + int(0.4 / dt))
            if found:
                anchors[i] = found
                prev_i, prev_end = i, found[1]
    return anchors


def label_movements(speed, times, sequence, anchors, min_s=0.3, max_s=1.5, stop=0.5):
    """Split the form into movements and name each one from the form's sequence.

    anchors: {position in sequence: (start frame, end frame)} for movements found another way,
    like the kicks. start is None when only the end is known (a kihap or a snap).
    Each movement ends at the pause after it, so an anchor's start is moved back to the last real
    stop (speed under stop) within max_s before it. A dip during a step, like the cross step before
    a side kick, is not a stop. If there is no real stop, the last pause is used.
    Two anchors next to each other in the sequence share a boundary.
    Between the known boundaries, the movements are split at the deepest pauses.
    Before the first and after the last, each movement is between min_s and max_s long and
    ends (or starts) at the deepest pause in that range.
    Returns a list of (name, start frame, end frame).
    """
    dt = np.median(np.diff(times))
    lo, hi = int(min_s / dt), int(max_s / dt)
    last = len(speed) - 1
    edge = {}           # edge[i] = frame where step i starts, edge[i + 1] = where it ends
    prev_end = 0
    for k in sorted(anchors):
        start, end = anchors[k]
        if start is not None and k not in edge:
            before = pauses(speed, max(prev_end, start - hi), start + 1, lo)
            stops = [p for p in before if speed[p] < stop]
            edge[k] = stops[-1] if stops else (before[-1] if before else start)
        edge[k + 1] = end
        prev_end = end

    keys = sorted(edge)
    for a, b in zip(keys, keys[1:]):
        if b - a > 1:
            inner = deepest_pauses(speed, edge[a], edge[b], b - a - 1, lo)
            for j, f in enumerate(inner):
                edge[a + 1 + j] = f

    end = edge[keys[0]]
    for i in range(keys[0] - 1, -1, -1):            # walk backwards from the first known edge
        w0, w1 = max(0, end - hi), max(0, end - lo)
        end = w0 + int(np.argmin(speed[w0:w1 + 1]))
        edge[i] = end
    start = edge[keys[-1]]
    for i in range(keys[-1] + 1, len(sequence) + 1):  # walk forwards from the last known edge
        w0, w1 = min(last, start + lo), min(last, start + hi)
        start = w0 + int(np.argmin(speed[w0:w1 + 1]))
        edge[i] = start

    return [(sequence[i], edge[i], edge[i + 1]) for i in range(len(sequence))]


def label_steps(lm, times, sequence, db=None, snaps=(), marks=None):
    """Name every step of the form for one athlete: anchors from the double side kicks (first
    double kick on each leg), then the other kicks, the slow movement and the sounds, then the pauses.
    marks: {step number: (start s, end s)} marked by hand, used as anchors as they are. For footage
    where the tool loses a kick (my 30 fps competition clips), marking a few steps fixes the rest.
    Returns a list of (name, start frame, end frame)."""
    anchors = {n - 1: (int(np.searchsorted(times, a)), int(np.searchsorted(times, b)))
               for n, (a, b) in (marks or {}).items()}
    for i, name in enumerate(sequence):
        if name.startswith("double side kick") and i not in anchors:
            knee, lift = leg_signals(lm, "left" if "left" in name else "right")
            pair = find_double_kick(find_kicks(knee, times), lift, times)
            if pair:
                anchors[i] = (pair[0]["start"], landing(lift, pair[1]["end"]))
    anchors = find_anchors(lm, times, sequence, anchors, db, snaps)
    return label_movements(body_speed(lm, times), times, sequence, anchors)


def track_people(people):
    """Keep each athlete in the same slot in every frame, for team and pair videos.

    MediaPipe does not keep people in the same order from frame to frame. Each person found is
    matched to the slot whose hip was nearest (left to right) in the frames before.
    Slot 0 is the leftmost athlete in the first frame where everyone is found.
    people has shape (frames, max_people, 33, 3).
    """
    n = people.shape[1]
    hip_x = (people[:, :, L_HIP, 0] + people[:, :, R_HIP, 0]) / 2
    full = np.where(~np.isnan(hip_x).any(axis=1))[0]
    if n == 1 or len(full) == 0:
        return people.copy()
    last_x = np.sort(hip_x[full[0]])
    out = np.full_like(people, np.nan)
    for f in range(len(people)):
        taken = []
        for p in range(n):
            if np.isnan(hip_x[f, p]):
                continue
            dist = np.abs(last_x - hip_x[f, p])
            dist[taken] = np.inf
            s = int(np.argmin(dist))
            taken.append(s)
            out[f, s] = people[f, p]
            last_x[s] = hip_x[f, p]
    return out


def follow_athlete(people, start, who=None, max_jump=1.0):
    """Follow one athlete through a video with other people in it (a crowd behind the mat).
    Starts on person `who` at frame `start`, then in every frame before and after takes whoever's
    hip is nearest to where the athlete just was. A person more than max_jump torso lengths away
    is someone else, so that frame is left empty. By default `who` is the person standing lowest
    in the frame, which is the one nearest the camera on the mat.
    Returns the athlete's landmarks, shape (frames, 33, 3)."""
    hip = (people[:, :, L_HIP, :2] + people[:, :, R_HIP, :2]) / 2
    sho = (people[:, :, 11, :2] + people[:, :, 12, :2]) / 2
    torso = np.linalg.norm(sho - hip, axis=2)
    seen = np.where(~np.isnan(hip[:, :, 0]).all(axis=1))[0]
    if who is None and len(seen):                   # nobody found at start: use the nearest frame with someone
        start = int(seen[np.argmin(np.abs(seen - start))])
    if who is None:
        who = int(np.nanargmax(np.nanmax(people[start, :, 27:29, 1], axis=1)))
    out = np.full(people.shape[:1] + people.shape[2:], np.nan)
    out[start] = people[start, who]
    for step in (1, -1):
        last, size, f = hip[start, who], torso[start, who], start + step
        while 0 <= f < len(people):
            dist = np.linalg.norm(hip[f] - last, axis=1)
            if not np.all(np.isnan(dist)):
                p = int(np.nanargmin(dist))
                if dist[p] < max_jump * size:
                    out[f] = people[f, p]
                    last = hip[f, p]
                    size = 0.9 * size + 0.1 * torso[f, p]     # the athlete gets bigger or smaller slowly
            f += step
    return out
