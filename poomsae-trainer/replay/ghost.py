# Ghost targets for the replay: show where the hand or limb should be, not just say it.
# - a hand that missed its KTA height: a faint band at the target height, a ghost hand on it,
#   and a thin line from the real hand to the ghost
# - a joint outside the elite range: a ghost limb from the athlete's own joint, at the nearest edge
#   of the elite range (the angle it would take to reach PERFECT)
# The ghost follows the body frame by frame, and only shows while the athlete still holds the end pose.
import numpy as np
from PIL import Image, ImageDraw
from kta import SIDE, HEIGHTS, height_band, torso
from summarise_steps import MARGIN_DEG

GOLD = (255, 214, 64)
JOINTS = {"knee": ("hip", "kne", "ank"), "hip": ("sho", "hip", "kne"),
          "elbow": ("sho", "elb", "wri"), "shoulder": ("hip", "sho", "elb")}   # angle at the middle point
STILL_PX = 0.3        # torso lengths the hand can move from its end position and still count as held
STILL_DEG = 15        # degrees the joint can change from its end angle and still count as held


def joint(measure):
    """'left_knee' -> the three body points (a, b, c), with the angle at b."""
    side, name = measure.split("_", 1)
    return tuple(SIDE[side][k] for k in JOINTS[name])


def angle(p, a, b, c):
    u, v = p[a] - p[b], p[c] - p[b]
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))


def ghosts_for_step(kta_results, ranges, values):
    """What to draw for one step. A failed hand height check gets a height ghost. Otherwise the
    joint furthest outside the elite range gets an angle ghost. Returns a list of ghosts (dicts)."""
    out = [{"kind": "height", "check": r["check"], "side": r["side"]}
           for r in kta_results if not r["passed"] and r["check"] in HEIGHTS]
    if out:
        return out
    worst, worst_off = None, MARGIN_DEG
    for m, (n, lo, med, hi, agree) in (ranges or {}).items():
        v = values.get(m)
        if not agree or v is None or np.isnan(v) or m.split("_", 1)[-1] not in JOINTS:
            continue
        off = max(lo - v, v - hi)
        if off > worst_off:
            worst, worst_off = {"kind": "angle", "measure": m, "target": lo if v < lo else hi}, off
    return [worst] if worst else []


def still_holding(lm, f, end, g):
    """Is the athlete still close to the pose they ended the step in?"""
    p, q = lm[f, :, :2], lm[end, :, :2]
    if np.isnan(p).any() or np.isnan(q).any():
        return False
    if g["kind"] == "height":
        w = SIDE[g["side"]]["wri"]
        return np.linalg.norm(p[w] - q[w]) <= STILL_PX * torso(q)
    a, b, c = joint(g["measure"])
    return abs(angle(p, a, b, c) - angle(q, a, b, c)) <= STILL_DEG


def draw_ghost(img, p, g):
    """Draw one ghost on an RGBA image. p: body points already scaled to the image."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    t = torso(p)
    if g["kind"] == "height":
        top, bottom = height_band(p, g["check"])
        mid_x = (p[11, 0] + p[12, 0]) / 2
        d.rectangle((mid_x - 0.9 * t, top, mid_x + 0.9 * t, bottom), fill=GOLD + (70,))
        hand = p[SIDE[g["side"]]["wri"]]
        target = (hand[0], (top + bottom) / 2)
        d.line((*hand, *target), fill=GOLD + (220,), width=3)
        r = 0.11 * t
        d.ellipse((target[0] - r, target[1] - r, target[0] + r, target[1] + r), fill=GOLD + (150,),
                  outline=(255, 255, 255, 220), width=2)
    else:
        a, b, c = joint(g["measure"])
        u, v = p[a] - p[b], p[c] - p[b]
        turn = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)               # which way the limb bends
        new = np.sign(turn or 1) * np.radians(g["target"])
        rot = np.array([[np.cos(new), -np.sin(new)], [np.sin(new), np.cos(new)]])
        end = p[b] + rot @ (u / (np.linalg.norm(u) + 1e-9)) * np.linalg.norm(v)
        d.line((*p[b], *end), fill=GOLD + (180,), width=max(5, int(0.1 * t)))
        r = 0.06 * t
        d.ellipse((end[0] - r, end[1] - r, end[0] + r, end[1] + r), fill=GOLD + (170,),
                  outline=(255, 255, 255, 220), width=2)
    img.alpha_composite(layer)
