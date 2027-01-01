# Sound from the video, used to find kihaps. A kihap is by far the loudest sound in a performance.
import subprocess
import imageio_ffmpeg
import numpy as np

STEP_S = 0.05   # loudness every 50 ms


def loudness(video, rate=8000):
    """Loudness of the video's sound in dB, every STEP_S seconds. Empty if there is no sound."""
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", video, "-vn",
                          "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(float)
    n = int(rate * STEP_S)
    if len(a) < n:
        return np.array([])
    rms = np.sqrt(np.convolve(a ** 2, np.ones(n) / n, mode="valid")[::n])
    return 20 * np.log10(rms + 1)


def loudest(db, start_s, end_s, min_above=15):
    """Time (s) of the loudest sound between two times, if it is at least min_above dB louder
    than the typical sound in the video. On my full Koryo the two kihaps are 22 dB above it."""
    a, b = int(start_s / STEP_S), int(end_s / STEP_S) + 1
    if len(db) == 0 or a >= min(b, len(db)):
        return None
    i = a + int(np.argmax(db[a:b]))
    return i * STEP_S if db[i] - np.median(db) >= min_above else None


def loud_sounds(db, start_s, end_s, min_above):
    """Times (s) of the sound peaks between two times that are at least min_above dB louder than
    the typical sound in the video, loudest first. Peaks are found on the whole soundtrack, so a
    peak right at the edge of the time range still counts."""
    from scipy.signal import find_peaks
    if len(db) == 0:
        return []
    peaks, _ = find_peaks(db, prominence=3)
    keep = [p for p in peaks if start_s <= p * STEP_S <= end_s and db[p] - np.median(db) >= min_above]
    return [p * STEP_S for p in sorted(keep, key=lambda p: -db[p])]


KIHAP_LOUDER = 3    # dB a kihap must be above every other sound in the form. In a loud arena my
                    # kihaps were only 3.3 dB above the crowd and the other rings (Brown ECTC)
KIHAP_UNSURE = 3    # a kihap step this close to the rest (either side) cannot be told apart: not judged
FLAT_AUDIO = 10     # if no sound gets this many dB above the typical level, the sound is too flat to judge


def loudest_db(db, start_s, end_s):
    """dB above the typical sound of the loudest moment between two times."""
    a, b = int(start_s / STEP_S), int(end_s / STEP_S) + 1
    return float(db[a:b].max() - np.median(db)) if len(db) and b > a else np.nan


def run_kihaps(db, times, steps, snaps=()):
    """USATKD Article 16: a kihap that is not made is a major mistake (0.3).
    The loudest sound in a kihap step (up to 0.5 s after it ends) must be KIHAP_LOUDER dB above the
    loudest sound in the rest of the form. Steps next to a kihap or a uniform snap are left out of
    the rest, since they are loud too. So are the kicks: in my competition uniform the double side
    kicks snapped up to 16 dB above the typical level, louder than some kihaps (Brown ECTC, Nov 21). On my video and the quiet elite clips, kihaps are 7 to 19 dB
    above everything else. Broadcast and crowd clips can be too flat to tell, so the kihap is not
    judged when no sound in the video gets FLAT_AUDIO dB above the typical level.
    Returns {step number: [result]} like the KTA checks."""
    if len(db) == 0 or loudest_db(db, 0, len(db) * STEP_S) < FLAT_AUDIO:
        return {}
    kihaps = [n for n, (name, s, e) in enumerate(steps, 1) if "kihap" in name]
    loud = set(kihaps) | {n for n, (name, s, e) in enumerate(steps, 1) if name in snaps}
    skip = {m for n in loud for m in (n - 1, n, n + 1)}
    skip |= {n for n, (name, s, e) in enumerate(steps, 1) if "kick" in name}
    rest = max((loudest_db(db, times[s], times[e]) for n, (name, s, e) in enumerate(steps, 1)
                if n not in skip and e > s), default=0.0)
    out = {}
    for n in kihaps:
        name, s, e = steps[n - 1]
        level = loudest_db(db, times[s], times[e] + 0.5)
        if -KIHAP_UNSURE < level - rest < KIHAP_LOUDER:
            continue                  # filmed from behind, my kihap was level with the crowd (R16)
        out[n] = [{"check": "kihap", "what": "kihap on this step", "passed": level >= rest + KIHAP_LOUDER,
                   "measured": f"loudest sound {level - rest:+.0f} dB against the rest of the form",
                   "deduction": 0.3, "page": "USATKD Article 16"}]
    return out
