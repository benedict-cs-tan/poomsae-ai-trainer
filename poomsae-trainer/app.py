# Poomsae AI Trainer: upload a video, pick the form, and get the replay, the accuracy score and feedback.
# Each athlete has a profile, and every upload is saved to it (SQLite), so progress shows over time.
# Run from poomsae-trainer:  streamlit run app.py
import datetime
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time

import altair as alt
import cv2
import pandas as pd
import streamlit as st

sys.path.insert(0, "pipeline")
from prep_video import video_warnings, target_size
from feedback import write_feedback, load_model

FORMS = ["Taegeuk 7", "Taegeuk 8", "Koryo", "Keumgang", "Taebaek", "Pyongwon", "Sipjin", "Jitae"]
READY = ["Koryo"]                 # forms with a sequence and rules in rules.yaml
DB = "profiles.db"
UPLOADS = "uploads"
PY = sys.executable               # the same Python (venv) that runs the app


def db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS athletes (name TEXT PRIMARY KEY)")
    con.execute("""CREATE TABLE IF NOT EXISTS sessions (athlete TEXT, date TEXT, form TEXT, camera TEXT,
                   accuracy REAL, judged INTEGER, steps INTEGER, seconds REAL, replay TEXT, report TEXT,
                   coaching TEXT)""")
    return con


# Seconds of work per second of video, measured on my Nov 19 practice (63 s, 60 fps, on my laptop).
# Only used to move the progress bar while a step runs; the bar jumps to the end of a step when it finishes.
PER_VIDEO_SECOND = {"copy": 6.7, "points": 5.4, "replay": 3.5}
COACHING_S = 75


def run(cmd, bar, start, end, label, expected_s):
    """Run one of the pipeline scripts, moving the progress bar from start to end while it works.
    Returns what it printed. Stops the app on an error. Output goes to a file, not a pipe, so a
    script that prints a lot cannot get stuck."""
    log = os.path.join(UPLOADS, "last_step.log")
    t0 = time.time()
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
        while proc.poll() is None:
            took = time.time() - t0
            bar.progress(start + (end - start) * min(0.95, took / expected_s),
                         text=f"{label}: {took:.0f} s of about {expected_s:.0f} s")
            time.sleep(1)
    out = open(log, errors="replace").read()
    if proc.returncode != 0:
        st.error("Something went wrong:\n\n" + out[-1500:])
        st.stop()
    bar.progress(end, text=f"{label}: done in {time.time() - t0:.0f} s")
    return out


def analyse(video, camera, athlete, form, performed):
    """Check the video, find the body points, judge the form and render the replay. Saves the session
    under the date of the performance, which may be earlier than the upload."""
    cap = cv2.VideoCapture(video)
    fps, w, h, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
    cap.release()
    for warning in video_warnings(fps, w, h, frames):
        if "bigger than 1080p" not in warning:      # that one is fixed below
            st.warning(warning)
    if frames == 0:
        st.stop()
    length = frames / fps                        # seconds of video, to estimate how long each step takes
    bar = st.progress(0.0, text="Starting...")
    big = target_size(w, h) != (w, h)
    total = 3 if big else 2
    if big:
        small = video[:-4] + "_1080.mp4"
        run([PY, "pipeline/prep_video.py", video, small], bar, 0.0, 0.25,
            "Step 1 of 3, making a 1080p copy", PER_VIDEO_SECOND["copy"] * length)
        video = small

    base = os.path.splitext(video)[0]
    run([PY, "pipeline/extract_mediapipe.py", video, base + ".npz", "1", "2", "6"],   # every frame, 6 pieces at once
        bar, 0.25 if big else 0.0, 0.7, f"Step {total - 1} of {total}, finding the body points",
        PER_VIDEO_SECOND["points"] * length)
    report = run([PY, "replay/render_replay.py", video, base + ".npz", base + "_replay.mp4", camera],
                 bar, 0.7, 1.0, f"Step {total} of {total}, judging every step and drawing the replay",
                 PER_VIDEO_SECOND["replay"] * length)
    bar.progress(1.0, text="Done. The coaching tips are written next, while you watch the replay.")

    score = re.search(r"estimated accuracy ([\d.]+) on (\d+) of (\d+) steps", report)
    seconds = re.search(r"^time ([\d.]+) s", report, re.M)
    con = db()
    con.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (athlete, performed.isoformat(), form, camera, float(score[1]), int(score[2]),
                 int(score[3]), float(seconds[1]) if seconds else None, base + "_replay.mp4", report, None))
    con.commit()
    con.close()


def show(session):
    """The replay, the score with what it covers, and the report for one saved session."""
    left, right = st.columns([3, 2])
    with left:
        st.video(session["replay"])
    with right:
        st.metric("Accuracy", f"{session['accuracy']:.1f} / 4.0")
        st.caption(f"on {session['judged']} of {session['steps']} steps. Presentation is judged by people as a "
                   "whole, so it gets pointers, not a number.")
        lines = session["report"].splitlines()
        misses = [re.sub(r"step\s+(\d+): MISS\s+", r"Step \1: ", l.strip()) for l in lines
                  if "MISS" in l and l.strip().startswith("step")]
        # my own coaching rules missed: wrong, but no official deduction
        misses += [re.sub(r"step\s+(\d+): BAD\s+", r"Step \1: ", l.strip()) + " (my rule, no deduction)" for l in lines
                   if ": BAD" in l and l.strip().startswith("step")]
        unsure = [l.strip() for l in lines if "not judged" in l or "partly judged" in l]
        tips = [l.strip() for l in lines if l.startswith("  ") and (", good:" in l or ", work on:" in l)]
        if session["seconds"]:
            st.write(f"Time: {session['seconds']:.1f} s (limit 90 s)")
        st.subheader("Accuracy mistakes")
        st.write("\n".join(f"- {re.sub(r' [(]rule: [^)]*[)]', '', m)}" for m in misses) or "None found.")
        st.subheader("Coaching")
        if not session["coaching"]:
            # written now, while the replay on the left is already playing, and saved for next time
            # the model works in the background while the bar moves, so the replay can be watched meanwhile
            result = {}
            worker = threading.Thread(target=lambda: result.update(zip(("tips", "note"), write_feedback(session["report"]))))
            worker.start()
            bar, t0 = st.progress(0.0), time.time()
            while worker.is_alive():
                took = time.time() - t0
                bar.progress(min(0.95, took / COACHING_S), text=f"Writing coaching tips: {took:.0f} s of about {COACHING_S} s")
                time.sleep(1)
            bar.empty()
            tips, note = result["tips"], result["note"]
            session["coaching"] = json.dumps({"tips": tips, "note": note})
            con = db()
            con.execute("UPDATE sessions SET coaching = ? WHERE rowid = ?", (session["coaching"], int(session["rowid"])))
            con.commit()
            con.close()
        coaching = json.loads(session["coaching"])
        for tip in coaching.get("tips", []):
            cue = f"  \n*Cue:* {tip['cue']}" if tip["cue"] else ""
            st.markdown(f"**{tip['tip']}** {tip['reason']}{cue}")
        if coaching.get("note"):
            st.caption(coaching["note"])
        st.subheader("Presentation")
        st.write("\n".join(f"- {t}" for t in tips) or "Close to the elites.")
        with st.expander("What this camera could not judge"):
            st.write("\n".join(f"- {u}" for u in unsure) or "Everything was judged.")
        with st.expander("Full report"):
            st.text(session["report"])


st.set_page_config(page_title="Poomsae AI Trainer", layout="wide")


@st.cache_resource
def start_loading_model():
    """Load the coaching model in the background once, when the app first opens."""
    threading.Thread(target=load_model, daemon=True).start()
    return True


start_loading_model()
st.title("Poomsae AI Trainer")

# profile: no login, just pick your name or add it
con = db()
names = [r[0] for r in con.execute("SELECT name FROM athletes ORDER BY name")]
with st.sidebar:
    st.header("Athlete")
    new = st.text_input("New athlete")
    if st.button("Add") and new.strip():
        con.execute("INSERT OR IGNORE INTO athletes VALUES (?)", (new.strip(),))
        con.commit()
        st.rerun()
    athlete = st.selectbox("Profile", names) if names else None
con.close()
if not athlete:
    st.info("Add your name in the sidebar to start.")
    st.stop()

upload_tab, history_tab = st.tabs(["Upload", "My progress"])

with upload_tab:
    with st.expander("How to film"):
        st.markdown("- Full body in frame, from the front or the back of the form\n"
                    "- A tripod is best, a steady phone works\n"
                    "- 30 fps or more, 1080p is enough\n"
                    "- A quiet room, so the kihap can be heard\n"
                    "- Solo. From a side or a corner, angles look different and are not judged")
    form = st.selectbox("Form", FORMS, index=FORMS.index("Koryo"))
    camera = st.radio("Where was the camera?", ["front", "rear"], horizontal=True,
                      format_func=lambda c: "In front of me (the judges' side)" if c == "front" else "Behind me")
    # the video may be uploaded days after the performance, so the athlete says when it was
    performed = st.date_input("Date of the performance", value=datetime.date.today(),
                              max_value=datetime.date.today(), format="YYYY-MM-DD")
    video = st.file_uploader("Video", type=["mp4", "mov"])
    if form not in READY:
        st.warning(f"{form} is not ready yet. Only Koryo is judged for now.")
    elif video and st.button("Analyse", type="primary"):
        os.makedirs(UPLOADS, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(UPLOADS, f"{re.sub(r'[^A-Za-z0-9]', '_', athlete)}_{stamp}.mp4")
        with open(path, "wb") as f:
            f.write(video.getbuffer())
        analyse(path, camera, athlete, form, performed)
        st.session_state["latest"] = True
    if st.session_state.get("latest"):
        con = db()
        last = pd.read_sql("SELECT rowid, * FROM sessions WHERE athlete = ? ORDER BY rowid DESC LIMIT 1", con, params=(athlete,))
        con.close()
        if len(last):
            show(last.iloc[0].copy())

with history_tab:
    con = db()
    past = pd.read_sql("SELECT rowid, * FROM sessions WHERE athlete = ? ORDER BY date, rowid", con, params=(athlete,))
    con.close()
    if past.empty:
        st.write("No uploads yet.")
    else:
        # accuracy is out of 4.0, so the chart always shows 0 to 4
        st.altair_chart(alt.Chart(past).mark_line(point=True).encode(
            x=alt.X("date:T", title="date"), y=alt.Y("accuracy:Q", title="accuracy", scale=alt.Scale(domain=[0, 4]))),
            width="stretch")
        st.dataframe(past[["date", "form", "camera", "accuracy", "judged", "steps", "seconds"]], hide_index=True)
        pick = st.selectbox("Watch a past upload", past.index, format_func=lambda i: f"{past.date[i]}  {past.form[i]}  {past.accuracy[i]:.1f}")
        show(past.loc[pick].copy())
