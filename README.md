# Taekwondo Poomsae AI Trainer

Upload a video of a taekwondo form (poomsae) and see the mistakes a judge would deduct, drawn on your own frames and explained in plain words.

![Four frames of a double side kick with the tracked skeleton, knee angle and kick height](docs/images/double_kick_left.jpg)

*Koryo's double side kick, measured by the first prototype: setup kick, rechamber, high kick, end.*

Poomsae judges take 0.1 off for every small mistake, and an athlete can't see most of them while performing. Most practice also happens without a coach. This trainer takes a video of a form, finds the mistakes a judge would deduct, shows each one on the athlete's own frames, and explains it in plain words. Every correction points to a measurement and a written rule.

I am a competitive poomsae athlete (ranked 17th in the US in my category). I wrote the rules the code checks, approved the coaching cues, and checked the output against my own competition footage and real judges' scores.

**In short**
- Names all 39 steps of the black belt form Koryo from one ordinary video, using pose tracking, kick detection and sound
- Checks each step against written competition rules, and can judge 34 of the 39 on my test clips
- Scored 3.1 where real judges gave 3.00, and 3.6 where a stricter panel gave 2.80 ([details](#testing))
- Runs on a laptop CPU with a local language model, so videos never leave the computer
- Has 83 automated tests

Built with Python, MediaPipe, OpenCV, Streamlit, SQLite and Ollama. It started as my final project for CS 1066 at Harvard.

## What it does

1. **Upload and pick the form.** The athlete uploads a video, picks the form and says where the camera was (front or back).
2. **Find the body.** MediaPipe Pose Landmarker Heavy finds 33 body points on every frame. It runs as it comes, with no training.
3. **Name every step.** Koryo comes out as 39 named steps. Kicks, kihaps and the slow 8-count strike anchor the sequence, and the rest is split at the pauses.
4. **Measure and grade.** Each step is checked against its rules. Accuracy starts at 4.0 and loses 0.1 per wrong part, or 0.3 for a major mistake such as a missed kihap. Each step gets one of four grades:
   - **PERFECT:** inside the elite range
   - **GOOD:** outside the elite range, no rule broken
   - **BAD:** breaks one of my own coaching rules, with no official deduction
   - **MISS:** breaks a Korea Taekwondo Association (KTA) or USA Taekwondo (USATKD) rule
5. **Replay.** The video plays back with the skeleton, step names, a hold timer and grade pop-ups. An end card shows the accuracy score, how many steps it covers, and presentation pointers.
6. **Coaching.** A language model on the laptop writes one tip per finding. Code turns the measurements into plain words first, and it drops any tip with a number or cue that doesn't match.

   ![Rule results and approved cues go to the LLM; code checks the numbers, then shows or rejects the tip](docs/images/llm_feedback.png)

Presentation (6.0 of the 10 points) gets pointers, not a number. Judges score it as a whole after the form. When I tried a number, it rated my practice clips the same as World Championships medallists.

Only Koryo is judged. The other seven forms are in the dropdown but not ready.

## Repo structure

```
README.md                 this file
docs/design-notes.md      every design decision and test result, with dates
docs/images/              figures for this README
poomsae-trainer/          all code (run everything from here)
  app.py                  Streamlit app: profiles, upload, replay, score, coaching
  rules.yaml              Koryo sequence and every rule the checks use
  cues.yaml               my approved coaching cues
  biomechanics.yaml       my approved reasons behind the tips
  pipeline/               video prep, pose extraction, clean-up, step labelling, checks, coaching
  replay/                 draws the replay video
  references/             elite clips: labels, measurements and ranges
  tests/                  pytest tests on made-up data with known answers
  model_tests/            the YOLO11 vs MediaPipe comparison that picked the pose model
  analyses/               early one-off rule checks from the first prototype
```

`poomsae-trainer/README.md` describes each script. Videos, pose files, the model file and athlete profiles stay out of git.

## Setup and running

**Requirements**
- Python. I developed and tested on Python 3.14 on Windows 11.
- No GPU and no API key. Everything runs on the CPU.
- For coaching tips: about 16 GB of free RAM and [Ollama](https://ollama.com). The app still runs without it and says coaching is off.

**Install**
```bash
cd poomsae-trainer
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Download `pose_landmarker_heavy.task` from [Google's MediaPipe Pose Landmarker page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) and put it in `poomsae-trainer/models/`.

For coaching, install Ollama and pull the model once:
```bash
ollama pull gpt-oss:20b
```

**Run the app**
```bash
streamlit run app.py
```
Open http://localhost:8501, add your name, pick Koryo, choose where the camera was and the date you performed, and upload a video. A one-minute 4K video takes about 15 minutes on my laptop. Most of that is copying it to 1080p and finding the body points.

**Filming:** full body in frame, from the front or the back, 30 fps or more, solo, in a room quiet enough to hear the kihap. Corner and side views are flagged, not judged.

**Run the tests**
```bash
pytest -q
```

## Testing

**Unit tests.** There are 83 pytest tests, and all pass. They run on made-up data with known answers, covering:
- kick detection and hold time
- left/right swap clean-up
- step labelling and per-part deductions
- the KTA checks and the coaching text checks
- video prep and the score staying between 0 and 4

The coaching tests use a fake model, so they need no Ollama.

**Real footage.** I tested on my own Koryo performances, including four rounds filmed at Brown ECTC (Nov 21) where I have the judges' accuracy scores:

| Clip | Trainer | Judges | Steps judged |
|---|---|---|---|
| Brown round of 64, front | 3.1 | 3.00 | 34 of 39 |
| Brown round of 16, front | 3.6 | 2.80 | 34 of 39 |
| Nov 19 practice (filmed to my protocol) | 3.6 | none | 34 of 39 |

On the Nov 19 practice, every step was named correctly with no help. On the competition clips, I marked the double side kicks and the slow strike by hand where tracking lost me in the crowd. The round of 16 panel was stricter for everyone: my teammate's score also dropped about 0.2.

**Elite references.** I left one elite athlete out at a time. Angle rules built from so few athletes failed real medallists too often, so the elite range gives feedback, never deductions.

I checked step boundaries and grades by eye against video frames throughout. `docs/design-notes.md` records each test.

## Known limitations and bugs

- **One 2D camera.** The front kick arm check (steps 10 and 14) gave two false MISSes on my round of 64. It measures how straight the arm is, not where it points, and once the hand was hidden behind the leg. Without them the score would be about 3.3.
- **Kick height from a diagonal view** can be wrong. Step 6 on my round of 64 is a likely false alarm.
- **It only deducts what it can see.** Five of Koryo's 39 steps have no check or are hidden from the camera, and foot shape (blade or sole) can't be measured from MediaPipe's 3 foot points. That makes it generous against strict panels, as in the round of 16.
- **Competition clips need help.** In a crowd, the replay script takes a time when I'm in view and hand marks for steps tracking lost. The app has no screen for this yet.
- **Step labelling is tuned on 60 fps.** At 30 fps some boundaries moved by up to 2 s on my practice clip.
- **Slow on a laptop.** A full form takes about 15 minutes, and coaching about 70 to 110 seconds.
- **Small elite set.** The ranges come from 7 clips of 10 athletes.

## Next steps

1. Fix the front kick arm check to measure where the wrist is, and skip it when the hand is hidden.
2. Add checks for the steps it skips: the double fist block and the forward steps near the end.
3. Run a blind test on clips the trainer was never tuned on, and find the deductions it misses on the round of 16.
4. Let the athlete click on themselves in the app, instead of typing a time.
5. Judge kick height reliably from diagonal views.
6. Add Taegeuk 8, the next form.

## Credits and sources

**Software**
- [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) (Google) finds the body points.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) was used only in the model comparison.
- [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) (OpenAI, open weights) runs through [Ollama](https://ollama.com).
- [Streamlit](https://streamlit.io), [OpenCV](https://opencv.org), NumPy, SciPy, pandas, Pillow, Matplotlib and imageio-ffmpeg.

**Rules**
- World Taekwondo and USA Taekwondo Poomsae Competition Rules
- Korea Taekwondo Association 2026 poomsae rules (the Koryo standards)

**Elite references:** public videos of World Taekwondo Championships medallists, finalists from the Eastern Collegiate Taekwondo Conference at MIT, and a demonstration athlete. The clips are stored only as body points.
