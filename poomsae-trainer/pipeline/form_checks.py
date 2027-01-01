# Checks on the whole form, not one step.
# - USATKD 1.2.4.4: a stop during the form of 3 s or more (forgetting the next move) is a major mistake, 0.3.
# - USATKD 1.1 and 2.3.1: a recognized poomsae lasts up to 90 s. Going over costs 0.3 from the final
#   score, taken by the referee, not the judges.
import numpy as np
from measure import body_speed, slow_runs

STOP_S = 3.0          # a stop this long is a major mistake
STILL = 0.25          # nearly still: body speed (0.5 s average) under this share of the athlete's median speed
TIME_LIMIT_S = 90.0   # recognized poomsae, USATKD 1.1


def long_stops(lm, times, steps):
    """Stops of STOP_S or more inside the form. Leaves out the slow strike and the step after it
    (the 8-count strike ends in a held pose, and its end is the hardest step boundary to find: on elite
    clip 6 the held end of the strike looked like a 2.9 s stop). On the elites and my clips the longest
    stop anywhere else is 0.33 s.
    Returns {step number: [result]} like the KTA checks, only for the stops found."""
    speed = body_speed(lm, times)
    dt = np.median(np.diff(times))
    n = max(1, int(0.5 / dt))
    avg = np.convolve(np.nan_to_num(speed, nan=0), np.ones(n) / n, mode="same")
    still = avg < STILL * np.nanmedian(speed)
    for i, (name, s, e) in enumerate(steps):
        if name.startswith("slow"):
            still[s:e + 1] = False
            if i + 1 < len(steps):
                still[steps[i + 1][1]:steps[i + 1][2] + 1] = False
    still[:steps[0][1]] = False          # before the form and after the last step starts (the final pose)
    still[steps[-1][1]:] = False
    out = {}
    for a, b in slow_runs(still):
        length = (b - a) * dt
        if length >= STOP_S:
            step = next((k for k, (name, s, e) in enumerate(steps, 1) if s <= a <= e), len(steps))
            out.setdefault(step, []).append({"check": "stop", "what": "no stop of 3 s or more during the form",
                                             "passed": False, "measured": f"stopped for {length:.1f} s",
                                             "deduction": 0.3, "page": "USATKD 1.2.4.4"})
    return out


def form_time(times, steps):
    """Seconds from the start of the first step to the end of the last, and whether it is over the limit."""
    seconds = float(times[steps[-1][2]] - times[steps[0][1]])
    return seconds, seconds > TIME_LIMIT_S
