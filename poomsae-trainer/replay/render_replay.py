# Rhythm-game style replay of my Koryo: skeleton, the name of each movement, hold timer,
# and a grade for each double side kick. Everything comes from the landmarks, nothing is typed in.
# MISS = breaks one of my rules, GOOD = passes the rules but outside the elite range,
# PERFECT = passes the rules and inside the elite range (see rules.yaml).
# Usage: python replay/render_replay.py <video> <poses.npz> <out.mp4>
import csv
import os
import re
import subprocess
import sys
import cv2
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import imageio_ffmpeg
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from measure import (LEGS, leg_signals, find_kicks, find_double_kick, kick_timing, hold_span,
                     body_speed, label_movements, landing, find_anchors)
from audio import loudness, run_kihaps
from clean import load_poses
from check_rules import grade_kick
from summarise_references import summarise
from summarise_steps import step_ranges, with_mirrors, judge_step, load_clips, MARGIN, MARGIN_DEG
from presentation import form_measures, pointers, in_range_share, load_elite
from form_checks import long_stops, form_time, TIME_LIMIT_S
from feedback import plain_note
from kta import run_kta, back_to_camera, not_judged
from transitions import run_transitions
from measure_steps import step_rows
from ghost import ghosts_for_step, still_holding, draw_ghost

LONG_SIDE = 960                 # the replay's longest side in pixels: small files, still readable on a projector
# grade colours (RGB): gold, green, red, like a rhythm game
# PERFECT: inside the elite range. GOOD: outside it (presentation feedback). BAD: breaks one of my own
# coaching rules (the double side kick hold and knee lock), no official deduction. MISS: breaks a KTA or
# USATKD rule, an accuracy deduction.
COLOURS = {"PERFECT": (255, 214, 64), "GOOD": (120, 235, 140), "BAD": (255, 160, 60), "MISS": (255, 90, 90)}
ACCENT = (110, 220, 255)        # step counter and hold bar
SK = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24), (23, 24),
      (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]


def font(px, italic=False):
    """Bold font that ships with matplotlib, so it works on any computer."""
    style = "italic" if italic else "normal"
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold", style=style))
    return ImageFont.truetype(path, int(px))


def wrap(draw, text, fnt, width):
    """Split text into lines that fit in width pixels."""
    lines, line = [], ""
    for word in text.split(" "):
        test = (line + " " + word).strip()
        if line and draw.textlength(test, font=fnt) > width:
            lines.append(line)
            line = word
        else:
            line = test
    return lines + [line]


def text(draw, xy, words, fnt, colour, anchor="mm", stroke=3):
    """Text with a dark outline so it shows on any background."""
    draw.text(xy, words, font=fnt, fill=colour, anchor=anchor, stroke_width=stroke, stroke_fill=(0, 0, 0))


def glow_text(img, xy, words, fnt, colour):
    """Big text with a soft glow behind it, for the grade pop-up."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text(xy, words, font=fnt, fill=colour + (255,), anchor="mm", stroke_width=6,
                               stroke_fill=colour + (255,))
    img.alpha_composite(layer.filter(ImageFilter.GaussianBlur(12)))
    text(ImageDraw.Draw(img), xy, words, fnt, (255, 255, 255), stroke=0)
    ImageDraw.Draw(img).text(xy, words, font=fnt, fill=colour + (0,), anchor="mm", stroke_width=2,
                             stroke_fill=colour + (255,))


def screen_notes(g):
    """The notes to show on screen, in plain words (the measured numbers and the rule are in the report).
    A MISS shows its first two problems, a GOOD only the joint its ghost is drawn for."""
    notes = [plain_note(n) for n in g["notes"]]
    if g["grade"] == "GOOD" and g.get("ghosts"):
        label = g["ghosts"][0].get("measure", "").replace("_", " ")
        notes = [n for n in notes if n.startswith(label)] or notes[:1]
    return notes[:2] if g["grade"] in ("MISS", "BAD") else notes[:1]


def accuracy_left(costs):
    """Accuracy starts at 4.0 and loses each deduction. Like a judge's score, it stops at 0."""
    return max(0.0, 4.0 - sum(costs))


def bottom_fade(h, w, height):
    """Dark fade at the bottom of the frame so the step name is readable without a solid bar."""
    alpha = np.zeros((h, w, 1), np.float32)
    alpha[h - height:, :, 0] = np.linspace(0, 0.8, height)[:, None]
    return alpha


def find_and_grade_kicks(lm, times, sequence, rules, elite, marks=None):
    """Find each double side kick in the sequence, measure it and grade it.
    marks: {step number: (start s, end s)} marked by hand. A marked kick is only looked for inside its
    marks, and the marks are its step. If it is not found there (on a 30 fps competition clip the legs
    can swap labels at the top of the kick), it is judged like any other step, without a hold grade."""
    kicks, anchors = [], {}
    marks = marks or {}
    for i, name in enumerate(sequence):
        if not name.startswith("double side kick"):
            continue
        side = "left" if "left" in name else "right"
        knee, lift = leg_signals(lm, side)
        found = find_kicks(knee, times)
        if i + 1 in marks:
            a, b = marks[i + 1]
            anchors[i] = (int(np.searchsorted(times, a)), int(np.searchsorted(times, b)))
            found = [k for k in found if a <= times[k["peak"]] <= b]
        pair = find_double_kick(found, lift, times)
        if pair is None and i in anchors:
            print(f"{side}: no double side kick found inside the marks, judged as a normal step")
            continue
        if pair is None:
            sys.exit(f"No double side kick found on the {side} leg")
        setup, high = pair
        timing = kick_timing(knee, lift, times, setup, high, rules["knee_lockout_deg"])
        hold = hold_span(knee, lift, high["peak"], rules["knee_lockout_deg"]) or (high["peak"], high["peak"])
        grade, notes = grade_kick(timing, rules, elite)
        kicks.append({"side": side, "setup": setup["peak"], "hold_start": hold[0], "hold_end": hold[1],
                      "start": setup["start"], "grade": grade, "notes": notes, "timing": timing})
        anchors.setdefault(i, (setup["start"], landing(lift, high["end"])))   # the kick ends when the foot lands
        print(f"{side}: {grade}  hold {timing['hold_s']:.2f}s  " + "; ".join(notes))
    return kicks, anchors


def main():
    video, pose_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    camera = sys.argv[4] if len(sys.argv) > 4 else "front"    # "rear" for a video filmed from the back of the form
    # for a crowded competition clip: a time (s) when the athlete is the person nearest the camera
    follow = float(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "none" else None
    # steps marked by hand where tracking lost them, like "2:19.0-20.6,6:24.1-25.4,32:51.6-58.6"
    marks = {int(m.split(":")[0]): tuple(map(float, m.split(":")[1].split("-"))) for m in sys.argv[6].split(",")}         if len(sys.argv) > 6 else {}
    koryo = yaml.safe_load(open("rules.yaml"))["koryo"]
    rules, sequence = koryo["double_side_kick"], koryo["sequence"]
    review = yaml.safe_load(open("references/review.yaml")) or {}
    elite = summarise(list(csv.DictReader(open("references/references.csv"))), review)

    data = np.load(pose_path)
    lm, times, fps = load_poses(pose_path, follow_s=follow)[0][:, 0], data["times"], float(data["fps"])   # cleaned (clean.py)
    # fps is the rate the poses were found at. A 60 fps video analysed every 2nd frame has poses at
    # 30 fps, so the replay shows every 2nd video frame and plays at 30 fps.
    step = int(round(np.median(np.diff(data["frames"])))) if len(data["frames"]) > 1 else 1
    video_fps = float(data["video_fps"]) if "video_fps" in data else fps

    kicks, anchors = find_and_grade_kicks(lm, times, sequence, rules, elite, marks)
    for n, (a, b) in marks.items():          # marked steps that are not double side kicks (the slow strike)
        anchors.setdefault(n - 1, (int(np.searchsorted(times, a)), int(np.searchsorted(times, b))))
    db = loudness(video)
    anchors = find_anchors(lm, times, sequence, anchors, db, koryo.get('snaps', []))   # other kicks, slow strike, kihaps
    steps = label_movements(body_speed(lm, times), times, sequence, anchors)
    for n, (name, s, e) in enumerate(steps, 1):
        print(f"  {n:2d}. {times[s]:6.2f}-{times[e]:6.2f}s  {name}")

    # grade every step: KTA checks first (MISS), then the elite range (PERFECT or GOOD).
    # Steps the elites cannot be trusted on use the same step on the other side (mirrors).
    step_elite = with_mirrors(step_ranges(list(csv.DictReader(open("references/steps.csv"))), load_clips(), koryo["from_behind"]), koryo["mirrors"])
    hidden = back_to_camera(koryo["from_behind"], len(steps), camera)      # steps where the camera sees my back
    kta = run_kta(lm, times, steps, koryo["kta"], hidden)
    for n, res in run_kihaps(db, times, steps, koryo.get("snaps", [])).items():   # a missed kihap is a major mistake
        kta.setdefault(n, []).extend(res)
    for n, res in long_stops(lm, times, steps).items():     # a stop of 3 s or more is a major mistake
        kta.setdefault(n, []).extend(res)
    seconds, over = form_time(times, steps)                 # over 90 s: the referee takes 0.3 from the final score
    moves = run_transitions(lm, times, steps, koryo["transitions"], hidden)
    pops = []
    for row, (name, s, e) in zip(step_rows(lm, times, steps, fps), steps):
        n = row["step"]
        grade, notes, cost = judge_step(kta.get(n, []), step_elite.get(n, {}), row, moves.get(n, []))
        k = next((k for k in kicks if k["side"] in name), None) if name.startswith("double side kick") else None
        if k:
            # the double side kick keeps its own grade (my rules and the elite kicks), plus KTA
            if grade == "MISS":
                k["grade"], k["notes"] = "MISS", notes + k["notes"]
            elif k["grade"] == "MISS":
                # only my own kick rules failed (hold, knee lockout): KTA has no such rule, so there is no
                # official deduction. BAD says it is wrong without taking points.
                k["grade"] = "BAD"
            pops.append({"at": k["hold_end"], "grade": k["grade"], "notes": k["notes"], "cost": cost, "step": n, "name": name})
        elif grade:
            ghosts = ghosts_for_step(kta.get(n, []), step_elite.get(n, {}), row)   # where it should be
            pops.append({"at": e, "grade": grade, "notes": notes, "cost": cost, "ghosts": ghosts, "step": n, "name": name})
        if grade or k:
            print(f"  step {n:2d}: {pops[-1]['grade']:7s} " + "; ".join(pops[-1]["notes"]))
    # disclaimers: what could not be judged on each step (from behind, the hands are hidden)
    unsure = {n: not_judged(n, name, koryo["kta"], kta.get(n, []) + moves.get(n, []), hidden)
              for n, (name, s, e) in enumerate(steps, 1)}
    unsure = {n: why for n, why in unsure.items() if why}
    for n, why in unsure.items():
        print(f"  step {n:2d}: {why}")
    judged = sum(1 for n in range(1, len(steps) + 1) if kta.get(n) or moves.get(n))
    # the score only covers the steps that could be judged, so it is always shown with that coverage
    print(f"estimated accuracy {accuracy_left(p['cost'] for p in pops):.1f} on {judged} of {len(steps)} steps "
          f"({sum('partly' in w for w in unsure.values())} of them only partly)")

    # presentation: no number (it is judged by people, as a whole), just what is at elite level and what to work on
    rows = {r["step"]: r for r in step_rows(lm, times, steps, fps)}
    in_range = in_range_share(rows, step_elite, MARGIN, MARGIN_DEG)
    lean = float(np.nanmedian([r["trunk_lean"] for r in rows.values()]))
    tips = pointers(form_measures(lm, times, steps, in_range, lean), load_elite(), fps)
    print(f"time {seconds:.1f} s (limit {TIME_LIMIT_S:.0f} s)" + (": over, the referee takes 0.3 from the final score" if over else ""))
    print("presentation (no score, compared with the elites):")
    for cat, t in tips.items():
        for kind in ("good", "work on"):
            for tip in t[kind]:
                print(f"  {cat}, {kind}: {tip}")

    # render from half a second before the first movement to half a second after the last
    first = max(0, steps[0][1] - int(0.5 * fps))
    last = min(len(times) - 1, steps[-1][2] + int(0.5 * fps))
    pop = int(0.75 * fps)    # how long the grade stays on screen

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(data["frames"][first]))
    # half size for my 1080p phone videos, nearly full size for a 576p competition clip
    SCALE = min(1.0, LONG_SIDE / max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * SCALE) // 2 * 2
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * SCALE) // 2 * 2
    silent = out[:-4] + "_silent.mp4"
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    big, mid, small = font(h * 0.075, italic=True), font(h * 0.034), font(h * 0.022)
    # each step name in the big font, or a smaller one if it would need more than two lines
    probe = ImageDraw.Draw(Image.new("RGB", (w, h)))
    names = {}
    for n, (name, _, _) in enumerate(steps, 1):
        names[n] = (wrap(probe, name, mid, w - 40), mid, int(h * 0.042))
        if len(names[n][0]) > 2:
            names[n] = (wrap(probe, name, font(h * 0.026), w - 40), font(h * 0.026), int(h * 0.032))
    band = int(h * 0.05) + max(len(v[0]) * v[2] for v in names.values())
    fade = bottom_fade(h, w, int(band * 1.6))

    accuracy = 4.0      # accuracy starts at 4.0 and loses each KTA deduction, like a judge
    for f in range(first, last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        for _ in range(step - 1):          # skip the video frames that were not analysed
            cap.grab()
        frame = cv2.resize(frame, (w, h))
        frame = (frame * (1 - fade)).astype(np.uint8)
        p = (np.nan_to_num(lm[f, :, :2]) * SCALE).astype(int)

        # skeleton, with the kicking leg in the grade colour from lockout until the grade goes away
        for a, b in SK:
            cv2.line(frame, tuple(p[a]), tuple(p[b]), (255, 190, 90), 2, cv2.LINE_AA)
        for k in kicks:
            if k["hold_start"] <= f <= k["hold_end"] + pop:
                hip, knee, ankle = LEGS[k["side"]][:3]
                r, g, bl = COLOURS[k["grade"]]
                for a, b in [(hip, knee), (knee, ankle)]:
                    cv2.line(frame, tuple(p[a]), tuple(p[b]), (bl, g, r), 5, cv2.LINE_AA)

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")

        # ghost targets: from just before a step ends until its grade goes away, while the pose is held
        for g in pops:
            if g.get("ghosts") and g["at"] - int(0.5 * fps) <= f < g["at"] + pop:
                for ghost in g["ghosts"]:
                    if still_holding(lm, f, g["at"], ghost):
                        draw_ghost(img, lm[f, :, :2] * SCALE, ghost)
        draw = ImageDraw.Draw(img)

        # name of the movement being done now, at the bottom
        for n, (name, s, e) in enumerate(steps, 1):
            if s <= f < e:
                lines, name_font, line_h = names[n]
                y = h - int(h * 0.03) - line_h * len(lines)
                text(draw, (w // 2, y - int(h * 0.025)), f"STEP {n} / {len(steps)}", small, ACCENT, stroke=2)
                if n in unsure:      # say what this camera could not judge, wrapped to fit, above the step number
                    notes = wrap(draw, unsure[n], small, w - 40)
                    for i, note in enumerate(notes):
                        y_note = y - int(h * 0.055) - int(h * 0.028) * (len(notes) - 1 - i)
                        text(draw, (w // 2, y_note), note, small, (190, 190, 190), stroke=2)
                for i, line in enumerate(lines):
                    text(draw, (w // 2, y + line_h * i + line_h // 2), line, name_font, (255, 255, 255))

        head_x, head_y = p[0]
        for k in kicks:
            # the setup kick is not judged
            if abs(f - k["setup"]) <= int(0.2 * fps):
                text(draw, (head_x, head_y - int(h * 0.06)), "setup kick (not judged)", small, (230, 230, 230), stroke=2)

            # hold timer while the high kick is locked out, with a line at the rule's target
            if k["hold_start"] <= f <= k["hold_end"]:
                held = (f - k["hold_start"] + 1) / fps
                x0, x1, y0 = int(w * 0.25), int(w * 0.75), h - band - int(h * 0.03)
                fill = x0 + int(min(held / 0.5, 1) * (x1 - x0))
                draw.rounded_rectangle((x0, y0, x1, y0 + 10), 5, fill=(40, 40, 40, 200))
                draw.rounded_rectangle((x0, y0, max(fill, x0 + 10), y0 + 10), 5, fill=COLOURS[k["grade"]])
                target = x0 + int(rules["hold_s"] / 0.5 * (x1 - x0))
                draw.line((target, y0 - 5, target, y0 + 15), fill=(255, 255, 255), width=2)
                text(draw, (w // 2, y0 - int(h * 0.02)), f"HOLD {held:.2f} s", small, (255, 255, 255), stroke=2)


        # a grade pops in when a kick's hold ends or a graded step ends, shrinking from big to normal.
        # If two overlap, the newer one is shown
        # every deduction whose step has ended by now (summed, not subtracted frame by frame, so one whose
        # frame is never drawn, like a kick held for 0 s, is still counted)
        accuracy = accuracy_left(g["cost"] for g in pops if g["at"] <= f)
        live = [g for g in pops if 0 <= f - g["at"] < pop]
        if live:
            g = max(live, key=lambda g: g["at"])
            t = f - g["at"]
            size = font(h * 0.075 * (1.0 + max(0, 8 - t) * 0.05), italic=True)
            glow_text(img, (w // 2, int(h * 0.14)), g["grade"], size, COLOURS[g["grade"]])
            draw = ImageDraw.Draw(img)
            # which step the grade is for: it pops up as that step ends, when the caption below has
            # already moved on to the next step
            lines = wrap(draw, f"step {g['step']}: {g['name']}", small, w - 60)
            lines += [line for note in screen_notes(g) for line in wrap(draw, note, small, w - 60)]
            for i, line in enumerate(lines):
                text(draw, (w // 2, int(h * 0.21) + int(h * 0.03) * i), line, small, (255, 255, 255), stroke=2)

        # estimated accuracy score, top left
        text(draw, (20, int(h * 0.04)), "ACCURACY", small, (230, 230, 230), anchor="lm", stroke=2)
        text(draw, (20, int(h * 0.09)), f"{accuracy:.1f}", big, (255, 255, 255), anchor="lm", stroke=4)
        text(draw, (20, int(h * 0.14)), f"on {judged} of {len(steps)} steps", small, (190, 190, 190), anchor="lm", stroke=2)


        writer.write(cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR))

    # end card: presentation pointers over the last frame, for a few seconds, since judges give
    # presentation once, after the form
    card = Image.new("RGBA", img.size, (14, 14, 18, 255))
    draw = ImageDraw.Draw(card)
    y = int(h * 0.07)
    text(draw, (w // 2, y), "ACCURACY", small, (230, 230, 230), stroke=2)
    y += int(h * 0.05)
    text(draw, (w // 2, y), f"{accuracy_left(g['cost'] for g in pops):.1f}", big, (255, 255, 255), stroke=4)   # the full total, as in the report
    y += int(h * 0.045)
    text(draw, (w // 2, y), f"on {judged} of {len(steps)} steps", small, (190, 190, 190), stroke=2)
    y += int(h * 0.035)
    time_note = f"time {seconds:.1f} s, limit {TIME_LIMIT_S:.0f} s" + (": over, -0.3 from the final score" if over else "")
    text(draw, (w // 2, y), time_note, small, COLOURS["MISS"] if over else (190, 190, 190), stroke=2)
    y += int(h * 0.06)
    text(draw, (w // 2, y), "PRESENTATION", mid, ACCENT, stroke=2)
    y += int(h * 0.035)
    text(draw, (w // 2, y), "compared with the elites, no score", small, (190, 190, 190), stroke=2)
    for cat, t in tips.items():
        y += int(h * 0.05)
        text(draw, (w // 2, y), cat.upper(), small, (255, 255, 255), stroke=2)
        lines = [("+ " + tip, COLOURS["GOOD"]) for tip in t["good"]] + [("- " + tip, COLOURS["MISS"]) for tip in t["work on"]]
        for words, colour in lines or [("close to the elites", (190, 190, 190))]:
            for line in wrap(draw, words, small, w - 60):
                y += int(h * 0.03)
                text(draw, (w // 2, y), line, small, colour, stroke=2)
    frame = cv2.cvtColor(np.array(card.convert("RGB")), cv2.COLOR_RGB2BGR)
    for _ in range(int(5 * fps)):
        writer.write(frame)
    writer.release()

    # put the sound back from the original video (OpenCV only writes the picture)
    start_s, length_s = data["frames"][first] / video_fps, (last - first + 1) / fps
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent,
                    "-ss", f"{start_s:.3f}", "-t", f"{length_s:.3f}", "-i", video,
                    "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", out], check=True)       # the end card runs on after the sound
    os.remove(silent)
    print("saved", out)


if __name__ == "__main__":
    main()
