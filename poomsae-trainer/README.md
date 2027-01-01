# Poomsae AI Trainer: the code

What each script does and how to run it on its own. The app (`app.py`) runs the pipeline
scripts in order; the main README explains how to set up and run it. `model_tests/` and
`analyses/` are early scripts from the first prototype (Oct 12-13, 2026), kept because they
back up decisions in the design notes.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
mkdir -p models videos poses out
```

Put the pose models in `models/` (not in git, too big):

- `pose_landmarker_heavy.task` and `pose_landmarker_full.task` from
  https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- `yolo11m-pose.pt` and `yolo11x-pose.pt` (only for the model tests) from
  https://github.com/ultralytics/assets/releases

Videos go in `videos/` and stay out of git. Run every script from this folder
(the paths inside the scripts are relative to it).

## Scripts

### model_tests/ (YOLO vs MediaPipe)
| Script | What it does |
|---|---|
| `extract_pose.py` | Runs YOLO11 pose on a video, saves the biggest person's 17 keypoints per frame |
| `analyze_kicks.py` | Finds kicks in the YOLO keypoints and draws them |
| `compare_frames.py` | Draws the YOLO skeleton on a range of frames, cropped around the athlete |
| `compare_mediapipe.py` | Same strip with MediaPipe, for side-by-side comparison |

Result: YOLO lost the kicking leg at kick peaks. MediaPipe Heavy tracked it.

### pipeline/ (the stages the app will use)
| Script | What it does |
|---|---|
| `extract_mediapipe.py` | Video -> landmarks file (33 points x (x, y, visibility) per frame, plus MediaPipe's 3D guess). Optional: every n-th frame, and the video split into pieces run at once on different CPU cores |
| `extract_crop.py` | Second pass for an athlete who is small in the frame: runs MediaPipe again on a zoomed box that follows them |
| `analyze_mp.py` | Landmarks -> kicks above hip height, with height, knee angle, torso lean, and an image grid |
| `pick_athlete_by_color.py` | Group videos: picks the athlete by red jacket. A hack; the app should use click-to-select |

```bash
python pipeline/extract_mediapipe.py videos/oct3b.mp4 poses/mp_oct3b.npz 2 1
python pipeline/analyze_mp.py videos/oct3b.mp4 poses/mp_oct3b.npz oct3b
```

### analyses/ (rule checks)
| Script | What it does |
|---|---|
| `double_kick_frames.py` | Koryo double side kick split into chamber, low kick, rechamber, high kick |
| `measure_hold.py` | How long each high kick is held at lock-out |
| `scoop_check.py` | Taegeuk 8: does the left fist drop below ready height before the first block? |

```bash
python analyses/measure_hold.py poses/mp_oct3b.npz
python analyses/scoop_check.py poses/mp_oct3a.npz 7.4 8.5 8.5 9.3
```

### First prototype: double side kick with timestamps and rule checks
| File | What it does |
|---|---|
| `rules.yaml` | The full Koryo sequence (39 steps) and thresholds for the double side kick (165 deg lockout, 0.3 s hold). Height is set later from elite clips |
| `cues.yaml` | My approved coaching cues for each Koryo technique. Feedback may only use these |
| `pipeline/measure.py` | Knee angle, foot lift, finds each kick (start, peak, end), pairs them into a double side kick, hold time. Splits the form into steps and names them, anchored on the kicks, the slow strike and the kihaps |
| `pipeline/clean.py` | Cleans the landmarks before anything is measured: undoes left/right leg and arm swaps, removes one or two frame glitches, fills gaps up to 0.25 s |
| `pipeline/kta.py` | The KTA checks: a foot against the knee or nose, a hand against the neck or philtrum, solar plexus or hips, knee and elbow angles, upper body lean. `rules.yaml` says which step each one runs on |
| `pipeline/transitions.py` | How a step is done: whether the stance and hands finish together, and whether the supporting foot stays put in the double side kick |
| `pipeline/measure_steps.py` | Labels every step for each athlete and measures the pose it ends in and how long it took. `python pipeline/measure_steps.py all` rebuilds `references/steps.csv` from every clip in `references/clips.yaml` |
| `pipeline/summarise_steps.py` | Elite range for each step (angles from front and rear clips only, arm angles left out where the camera sees the back, the most extreme values trimmed), mirrored left to right where one side is missing, and the step grade with its deduction |
| `pipeline/presentation.py` | Presentation pointers with no number: six measures from the USATKD presentation categories, compared with the elite ranges in `references/presentation.csv`, turned into what is at elite level and what to work on |
| `pipeline/form_checks.py` | Whole-form checks: a stop of 3 s or more (major mistake) and the form time against the 90 s limit |
| `pipeline/feedback.py` | Coaching text from a local open-source model (gpt-oss 20B via Ollama), built only from the findings and my approved cues; tips with a number or cue that does not match are dropped |
| `biomechanics.yaml` | My five approved biomechanical principles, each with the reason a tip may give and the words that pick it |
| `app.py` | Streamlit app: athlete profiles (SQLite), upload, replay, score, coaching and progress over time |
| `.streamlit/config.toml` | Raises the upload limit to 1 GB, since a 4K phone video of a full form is 350 to 450 MB |
| `pipeline/audio.py` | Loudness of the video's sound, to find the kihaps, and the missed kihap check |
| `references/clips.yaml` | Each elite clip: who is in it, where the camera stands, which pose file to use, and steps found mislabelled |
| `pipeline/check_rules.py` | Prints each kick's timestamps and checks the judged kick against `rules.yaml` |
| `tests/` | pytest tests on made-up data with known answers, one file per part of the pipeline |
| `pipeline/draw_double_kick.py` | Draws the setup kick, rechamber, high kick and end at the times found, to check them by eye |

```bash
pytest -v
python pipeline/extract_mediapipe.py videos/koryo_first16s.mp4 poses/koryo_first16s.npz 1 1
python pipeline/check_rules.py poses/koryo_first16s.npz right
python pipeline/draw_double_kick.py videos/koryo_first16s.mp4 poses/koryo_first16s.npz right out/double_kick_right.jpg
```

Results on my full Oct 3 Koryo performance (62 s, 1080p, 60 fps). The first 16 s alone gives the same numbers:

| Leg | Setup kick | High kick | Knee at peak | Hold |
|---|---|---|---|---|
| Right | 5.95 s | 6.42 s | 180 deg | 0.42 s |
| Left | 11.37 s | 11.72 s | 179 deg | 0.48 s |

Both pass the lockout and hold rules. The first run counted the left high kick twice, because the knee
wobbled between 173 and 176 deg during the hold, and missed the left setup kick, which stays near the floor.
A kick now needs the knee to bend at least 30 deg on both sides of it, and the setup kick is found as the
knee straightening just before the high kick, however low it is. Both cases have their own test.

Still open: two other high kicks, filmed facing the camera at 16.4 s and 18.0 s, also match the double
side kick pattern. The tool reports the first match on each leg, which is right for Koryo, but it cannot
tell these kicks apart by itself. Labelling each movement from the form's known sequence (task 4) fixes this.

Unlike `measure_hold.py`, nothing is typed in by hand. The kicks are found from the knee angle.

### replay/
| Script | What it does |
|---|---|
| `render_replay.py` | Rhythm-game replay: skeleton, step names, hold timer, MISS/GOOD/PERFECT grades, accuracy score with how many steps it covers, and what each camera could not judge. Finds and grades the kicks itself and keeps the sound |
| `ghost.py` | Ghost targets drawn on a mistake: a band and ghost hand at the target height, or a ghost limb at the elite angle |

`double_kick_frames.py` and `measure_hold.py` still have frame numbers or kick times typed in
for the Oct 3 Koryo clip. `render_replay.py` now gets them from kick detection.

## Results from these scripts

- Koryo double side kick: rechamber 83 deg (right) vs 110 deg (left). High kicks held about 0.4 s.
- Taegeuk 8: left fist drops about 0.10 torso lengths below ready height before the first block (mild scoop).
- Group video: athlete found in 48% of frames, so multi-person needs a better method.
