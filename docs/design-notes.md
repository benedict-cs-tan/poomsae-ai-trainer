# Poomsae AI Trainer: design notes

Running list of decisions made so far. Update as rules and scope change.

## Mentor feedback (Oct 28 meeting)
- Priority 1: identify poses correctly, with timestamps (movement segmentation and labelling).
- Priority 2: make sure the base model (pose extraction) works before building features on top.
- Uploading the WT rulebook as the minimum standard is good.
- Build a test set of 5 to 10 videos the model should work well on.

## Scope
- End-of-semester target: athlete uploads a full Koryo performance and picks Koryo. The tool segments it into movements, labels each from the known sequence, and judges the double side kick. Unjudged movements show as "not yet checked".
- Build order (revised after mentor meeting): base model and segmentation with timestamps first, checked on the 5 to 10 video test set; then measurement and rule checks; then playback, rhythm, and feedback.
- Stretch: Taegeuk 8 sequence plus the scoop check, to test hand techniques.
- Roadmap, not promised: other techniques and forms, added through rules and measurements.
- No per-technique detectors. Only Koryo has the double side kick. A technique in one form does not mean it appears in others. I write each form's sequence myself.
- Later: scoring (accuracy deductions, presentation calibrated to judged scores), better foot tracking (whole-body model with toe points), multi-person footage.

## User inputs
- Athlete profile (created once): name, rank (belt or dan), competition category, optional kicking side preference. Keep minimal.
- Per upload: athlete, form performed, camera angle (side/front/back), date, context (training or competition), judged score if any. Frame rate read from file, warn if under 30 fps.
- Form performed is a fixed dropdown (no free text, to avoid typos): Taegeuk 7, Taegeuk 8, Koryo, Keumgang, Taebaek, Pyongwon, Sipjin, Jitae.
- Knowing the form tells the tool the sequence of movements to expect.

## Pose model
- MediaPipe Pose Landmarker Heavy (33 landmarks), used unchanged. No training or fine-tuning. Beat YOLO11 on kick peaks and motion blur in tests on my own clips.
- Known failures: kicks toward camera (foreshortening), kicks filmed from behind (flag, do not judge), group footage, occasional left/right leg swaps (clean-up stage).
- 3D landmarks tested and dropped (Nov 15). MediaPipe also guesses each point's depth. Clips 5 and 6 are the same athlete from the front and from behind. Her 2D angles differ by 8 deg on a typical measurement between the two clips, her 3D angles by 17 deg. The depth guess adds more error than it removes.
- A view from behind is a mirror image of the front, and an angle at a joint is the same in a mirror. So front and rear clips give the same 2D angles. A corner view does not.
- Crowds: with people behind the mat, the tool follows one athlete. It starts on the person nearest the camera and takes whoever is nearest to where the athlete just was. In clip 7 this finds him in 96 to 100% of frames once the form starts.
- Small athletes: a second pass runs MediaPipe on a zoomed box that follows the athlete (pipeline/extract_crop.py). It took clip 6 from 64% to 92% of frames. The box can cut off the foot in a side kick, so it is only used where it labels better.
- The athlete turns during a form, so one camera is side-on to some techniques and front-on or behind for others. Judge only techniques filmed at a usable angle; flag the rest.
- Foot shape (front kick ball of foot, side kick blade) not measurable with 3 foot points. Show a zoomed foot frame next to my reference photos.

## Landmark clean-up (pipeline/clean.py)
- Runs after loading the landmarks, before any measurement.
- Leg and arm swaps: MediaPipe sometimes swaps left and right for a frame or two, and sometimes decides the whole body faces the other way for a while. On my full Koryo it did that from 8.59 to 8.81 s, turning into the first back stance (checked against which foot is where in that stance). Comparing each frame only with the one before locked onto the wrong labels for 1.2 s. Now the labels for the whole clip are chosen together (Viterbi): swapping a frame costs a little, a limb jumping between frames costs a lot, and the cheapest choice wins.
- Hips go with the legs and shoulders with the arms, because they flip together.
- Glitches: a point more than 0.6 torso lengths from its median over 5 frames is removed. This catches one and two frame glitches. On an elite clip the kicking leg dropped to the hip for two frames during the hold. On my clip, the right hand flipped down to the hip for a frame.
- Gaps up to 0.25 s are filled with a straight line. Longer gaps stay empty.
- Result: my left setup kick was swapped onto the wrong leg at 11.31 to 11.34 s. Fixed, its peak moves from 11.37 to 11.32 s and the rhythm gap from 0.23 to 0.28 s, now inside the elite range. My right kick and the step labels do not change. Two elite left kicks are now measured properly (one was missed, one had its setup kick wrong).
- Limit: this trusts MediaPipe to be right most of the time. A long stretch filmed from behind could still be labelled the wrong way round.

## Filming protocol
- Full body in frame, 30 fps or higher, 1080p is enough. A tripod is best, but a steady phone works.
- Filmed from the front or the back of the form. From the back the hands are hidden on most steps, so fewer steps are judged.
- Camera at the front of the form, where the judges sit. Elite angles only come from clips filmed like this.
- A quiet room. Kihaps are found from the sound, and in a crowd or with music they do not stand out.

## Pipeline
Upload -> prepare (1080p, fps check) -> pose -> clean up -> segment movements at pauses and label from the form sequence -> measure and check rules (rules.yaml) -> output (frame-by-frame playback, rhythm scoring, LLM feedback) -> save to profile.

## Segmentation
- Each movement ends with a brief stillness. Split at dips in whole-body speed, then label segments by position in the form's sequence.
- Risk: combinations may not pause cleanly, so segment count may not match the list. Needs alignment logic or a manual boundary fix-up.
- Within the double side kick, use the knee angle (two extension peaks), not foot height, which merged the two kicks.
- Check boundaries against my hand-marked timings.
- Confirmed on my Koryo clip (Nov 5): the knife hand strike flows into the reverse punch with no pause, so they are one step for now. My full video has 68 pauses, far more than the movements, so labelling the whole form needs more anchors (other kicks, the slow hammer fist strike, kihaps from the audio).
- Full Koryo labelled (Nov 8): 39 steps, anchored on 11 things found another way. The 2 double side kicks, 4 front kicks and 2 single side kicks come from the knee angle. The kick on the right leg is the highest one in a window sized by the number of steps since the last anchor. The 8-count slow strike is the longest slow stretch (about 42 to 48.5 s on my video). The 2 kihaps are the two loudest sounds, about 22 dB above the rest.
- An anchor's step starts at the last real stop before it. A dip during the cross step before a side kick is not a stop.
- Checked against frames on my full video: steps 1 to 32 line up. Steps 33 to 38 fell behind from 49 s. Two causes: the camera zoomed in at 55 s, which looked like movement, and I am far from the camera there, so the speed is noisy.
- Fixes: body speed is now measured from the middle of the hips and scaled by the torso in each frame, so camera pan and zoom do not count. The three high and low knife hands end with a loud snap of my uniform (10 to 12 dB above the rest), so they are found from the sound like the kihaps. A sound only fixes where its step ends.
- Slow strike split in two (Nov 15): some athletes open their arms faster partway through the 8-count strike, which broke it into two slow stretches. A fast gap of up to 1.2 s between two slow runs of at least 1 s now counts as slow. This also fixed one athlete in the gold team clip.
- Clips that start early (walking on, bowing) get a start time, so the labels begin with the form.
- Later: judge the transitions between steps, not just the end poses. How long each pause is, how the body travels from one stance to the next, and pre-steps or extra motion before a technique (already a Taegeuk 8 rule). Transitions are also where rhythm and flow show up.

## Rules (provisional, mine)
- Koryo double side kick: first kick is a setup and is not judged. Second kick must be high, knee locked out (165 deg or more), and held so judges can see it (placeholder 0.3 s; I currently hold about 0.4 s).
- Taegeuk 8: no scooping on the first double fist block (left fist chamber starts above the belt). No pre-step into the half mountain block or the double knife hand block in back stance.
- Single side kick: hold it a moment in the air with the knee locked. My right one locked for only 0.05 s, then the knee bent back while the foot stayed up. Elite threshold not set yet: the team and pair clips swap legs on the right kick, and the knee angle is noisy at 30 fps.
- Front kick: ankle straight, toes pulled up. Side kick: blade foot leads, not the sole.
- rules.yaml holds each form's sequence and each technique's criteria, so they can change without touching code.

## Feedback and biomechanics
- Each tip follows: measurement -> rule -> biomechanical reason -> coaching cue. Code supplies the measurement and rule result; the LLM writes the reason and cue from an approved list of principles.
- My approved cue: pressing the supporting foot hard into the floor helps recover from Koryo's second side kick into the forward stance single knife hand block.
- Lever length (rechamber tightness) and supporting foot pivot for the double side kick. Later: kinetic chain order (hip, knee, foot peak speed), balance (centre of mass over standing foot), stance geometry.
- 2D estimates, so keep balance tips gentle. Technique cues only, no injury or medical advice.

## Elite reference
- A fixed reference, not training data. Store landmarks only, not video.
- Seven clips, ten athletes (references/clips.yaml):
  - World Championships 2026: the Korea male team under 30 (gold), a medallist and a medallist pair. Filmed from the front.
  - A demonstration athlete, once from the front (clip 5) and once from behind (clip 6). Counted as one athlete.
  - A training-hall clip where the camera walks around the athlete (clip 4). Timing only.
  - Two MIT Eastern Collegiate Taekwondo Conference (ECTC) finalists filmed from a corner of the mat (clips 7 and 9). Timing only.
- Left out: clip 8 (the athlete is far away at the start, so her first double side kicks are missed even when zoomed) and clip 10 (a team of three where two athletes overlap from the camera).

## Elite rules for every step
- The elite clips are full performances, so every step is labelled on each elite athlete too. At the end of each step I measure the pose it ends in (knees, hips, elbows, shoulders, trunk lean, stance length) and how long the step took.
- A team or pair clip only counts for a step when its athletes end it at the same time (within 0.25 s). In the team of three, one athlete may be left out as an outlier. If a team disagrees, only that clip's rows are dropped.
- A solo athlete has nobody to check against. Steps I checked against frames and found mislabelled are listed in clips.yaml and left out. A step squeezed into less than 0.2 s was not found properly and is left out too.
- Angles only come from clips filmed from the front or the back. Timing comes from every clip.
- The body hides the arms on steps where the camera sees the athlete's back, so arm angles are left out there. Clip 6 was filmed from behind, and its elbow and shoulder angles on those steps had stretched the elite range. Leaving them out (Nov 22) let 14 more arm measurements become rules, such as the shoulders at steps 4, 23 and 27. Steps 16 to 19 and 33 to 39 have no arm ranges now, since only clip 6 sees the arms there. Steps 9 and 25 each lost a shoulder rule: with five values left, the most extreme ones are no longer trimmed, and one mislabelled athlete stretches the range.
- With six or more values, the lowest and highest are trimmed, so one wrong label cannot stretch the range. A measurement needs at least three different athletes.
- A measurement only becomes a rule when the elites agree on it: angles within 20 deg of each other, stance within 0.5 torso lengths, timing within 0.4 s.
- Leave-one-out test (Nov 15): I left each front-camera elite out, built the range from the others, and judged them with it. The old rule (an angle more than 10 deg outside the range costs 0.1) failed medallists on 30% of their steps. Half their steps land within 5 deg of the range, but one in ten lands more than 47 deg outside, mostly leftover tracking or labelling errors.
- So being outside the elite range no longer costs accuracy. Under USA Taekwondo (USATKD) Article 16, matching the elites is presentation, judged on the whole performance. My step is PERFECT inside the range and GOOD outside it, with a note.

## KTA checks (pipeline/kta.py)
- Koryo's technique standards come from the Korea Taekwondo Association (KTA) 2026 rules (pages 55 and 56), plus the general kick and stance standards (pages 38, 39 and 45). I listed every item and kept the ones a 2D video can measure: foot against the knee or nose, hand against the neck or philtrum, solar plexus or hips, elbow and knee angles, upper body lean, timing.
- Each failed check is a MISS. USATKD 1.2.2 takes 0.1 each time a stance, hand or foot technique is wrong, so a step loses 0.1 for each wrong part (stance, hands, kick, timing). Two checks on the same part count once. A major mistake costs 0.3. The replay keeps an estimated accuracy score that starts at 4.0, like a judge.
- Missed kihap (major, 0.3): rules.yaml marks the kihaps at steps 13 and 39. The loudest sound in a kihap step must be at least 4 dB above everything else in the form, leaving out the steps next to a kihap or a uniform snap. In quiet clips kihaps are 7 to 19 dB above the rest. Broadcast clips are too flat to tell, so the kihap is not judged when nothing in the video gets 10 dB above the typical level. On the elites this judges 14 kihaps and passes 13. The one failure is in a crowd recording.
- Every check was run on the six elite athletes first. Medallists should pass, so a check they fail is measuring the wrong thing. Three were fixed or removed this way:
  - Hand below the hip during the double side kick: measured down the picture, no elite passed, because the body tilts in a side kick. It is now measured along the torso and only counts a hand clearly below the hips. 7 of 10 elite kicks pass. This is the least certain check.
  - Back stance shin at 60 to 70 deg: removed. The back knee points towards the camera, so the shin looks more upright in 2D (the elites measure 76 to 82 deg).
  - Walking stance at the palm heel press: removed. The press lands while the foot is still stepping, and half the elites failed it.
- Not judged, because the video cannot see them: hand shape (arc hand, vertical fist, bent wrist), the foot blade, and whether the first kick is shaped like a roundhouse.
- With my back to the camera (steps 16 to 19 and 33 to 39), checks that need the hands or the kicking foot are skipped. On my front kick at 23.6 s the kicking foot is hidden behind my body.
- Steps the elites cannot be trusted on borrow the elite ranges from the same step on the other side, with left and right swapped.
- My full Koryo: 37 of 39 steps judged. Three KTA misses: the arc hand strike at step 11 ends at face height, and both target punches end about 0.3 torso lengths above the solar plexus. I checked step 11 against the frame. Both kihaps pass.

## Accuracy estimate
- The first estimate was 3.7 for my full Koryo, far too high: only three things could cost points. Three changes:
  - A pose angle clearly outside the elite range (more than twice the margin) now costs 0.1, once per step, since one bad stance throws off several angles together. Being slow or fast does not cost accuracy, because WT scores rhythm under presentation.
  - Two small mistakes from KTA page 29 about how a step is done: the stance and hands not finishing together (limit 0.53 s, which 95% of 77 elite steps meet), and the supporting foot moving in the double side kick (limit 0.75 torso lengths, elites move 0.19 to 0.66). The foot check only works for the double side kick: front kicks and single side kicks include a step into the kick, so the elite values were all over the place.
  - The elites are scored the same way, on the steps their labels can be trusted on. They lose about 0.005 to 0.01 per step (about 3.7 to 4.0 over a form), one team member 0.028. I lose 0.029 per step, 3.0 for the form.
- Calibration against real scores: elite1 is the Korea Male Team Under 30 (OH Min Hyeok, PARK Hangyeol, KIM Tae-Woo), gold at Chuncheon 2026. Their match totals were 9.12 to 9.29. WT does not publish the accuracy split for those matches, and I do not know which round the clip is, but presentation is out of 6.0, so their accuracy was at least 3.12 in every round.
- A gold medal team performing in sync should score almost the same, so every deduction my system gave them was checked. That found a bug (a missing body point counted as a failure), a forward stance limit too tight for 2D (now 155 deg), and an unreliable slow strike timing (now 5 to 11 s). After the fixes the three team members come out at 3.8, 3.6 and 3.8, above the 3.12 floor and close to each other. My full Koryo stays at 3.0.
- Nov 15, with the elite range moved to presentation: my Oct 3 practice comes out at 3.5 (steps 11, 20, 21, 26 and 27, 0.1 each). The gold team comes out at 3.8, 3.8 and 3.8 on their trusted steps.
- The new solo clips come out lower, 3.3 to 3.7, with all 39 steps judged. Several of their deductions are false alarms: a target punch measured at a 26 deg elbow from behind, where the arm is hidden, or a spear hand timed from a slightly wrong step end. So my 3.5 cannot yet be read as below every medallist. Next: run every KTA check on the new clips and fix or drop the ones that fail elites, as I did with the first six athletes.
- Best calibration still to come: a judged competition performance of my own, filmed to my protocol, compared with the judges' accuracy score.

## Replay and rhythm
- Frame-by-frame playback for review, with skeleton and corrections drawn at key moments.
- Rhythm-game style overlay (like DanceRush Stardom, DDR, DJMAX), kept minimal so the athlete stays the focus. Step name at the bottom over a soft fade, glowing grade pop-up: Perfect/Good/Bad/Miss for each movement and each pause, hold timer. The combo counter was dropped (Nov 22): it pulled the eye away from the athlete. Shown in Streamlit.
- Timing judgments need the elite reference, so rhythm scoring follows it.
- Ghost targets (from my mentor's critique): on a missed hand height, a faint gold band at the target height, a ghost hand on it and a line from my real hand. On a GOOD step, a ghost limb from my own joint at the nearest edge of the elite range, the angle it would take to reach PERFECT. The ghost follows my body and only shows while I hold the end pose. On screen a note only says what was measured. The rule is in the printed report.

## Brown ECTC calibration (Nov 21 to 22)
- Four 30 fps phone clips of my Koryo at Brown ECTC: R64 from the front and from the back corner, R32 from the front, R16 from the back corner. My judges' accuracy: 3.00, 2.87, 2.80.
- The zoomed second pass found me in 89 to 97% of frames, up from 61 to 81%. The tool still lost some anchors (a double side kick where the legs swap labels, a slow strike broken up by tracking glitches from behind), so I marked those three steps by hand. label_steps now takes these marks.
- Kihaps: my uniform snapped louder on the double side kicks than some kihaps, so kicks are left out of the comparison. In a loud arena my kihaps were only 3.3 dB above the rest, so the margin is now 3 dB. A kihap within 3 dB either side is not judged.
- Results with marks: R64 front 3.3 on 34 of 39 steps, R64 back 3.6 on 25, R32 3.6 on 22, R16 3.4 on 25. A back clip judges fewer steps, so it scores higher. Each move it cannot judge now says why.
- Spear hand thrust late after landing (steps 23 and 29) shows up in all four clips.
- A fifth clip, R16 from the judges' side: 3.6 on 34 of 39 steps against my judges' 2.80. The R16 panel was stricter for everyone. My teammate's accuracy dropped about 0.2 from earlier rounds, the same as mine. So the tool sits 0.3 to 0.6 above my judges on front clips. The tool does not adjust for panels: the same performance gets the same score.
- Tested and dropped: front heel lift, stance length and hips over the back foot in back stance. None separated my errors from the elites in 2D. Back stance steps stay unjudged.
- Added: toes turned out in horse-riding stance (KTA page 38). Elites reach 0.27 torso lengths of sideways toe shift, my Oct 3 right foot 0.31 to 0.37. Some elites turn out a little too, so smaller turnout is not flagged.

## Presentation without a number (Nov 23)
- USATKD 1.3: presentation is 6.0 (speed and power, rhythm and tempo, expression of energy, 2.0 each), judged once for the whole form, after it ends. Accuracy is deducted in real time.
- Measures from the USATKD wording: where in each move the hand or foot is fastest ("a soft start, accelerating"), top speed, time to stop after the top speed ("greatest power at the instant of the strike"), how much top speed changes from move to move (deduct "if the speed, power and rhythm are presented with no changes"), share of end poses inside the elite range ("range of movement"), and upper body lean (posture). Eyes, focus, attitude and the uniform cannot be seen in 2D.
- I tried turning these into a number, anchored at the Brown ECTC gold medallist's presentation (5.17). It came within about 0.2 of my judges on my R64 and R16 rounds, but it scored my practice clips the same as the Worlds medallists (4.7 to 4.8). Presentation is subjective and the measures only see part of it, so the tool gives no presentation number and no final score.
- Instead, an end card after the form lists what is at elite level and what to work on, per category. A measure more than half an elite range worse than the elite median is something to work on. Stop time is skipped below 50 fps, since blur makes every stop look slow.
- My competition clips show the flattest rhythm of anyone (speed variation 0.29 to 0.41, elites 0.38 to 0.71). My lowest presentation score from the judges (4.33, R16) came with the flattest rhythm (0.29).

## Stops, time, app and coaching text (Nov 23)
- A stop of 3 s or more during the form is a major mistake (USATKD 1.2.4.4). Nearly still means body speed under a quarter of the athlete's median. The slow strike and the step after it are left out: on elite clip 6 the held end of the strike looked like a 2.9 s stop. Everywhere else the longest stop on the elites and my clips is 0.33 s.
- Form time is checked against the 90 s limit for recognized poomsae. Going over costs 0.3 from the final score, taken by the referee, so it is shown on the end card, not taken from accuracy. My Nov 19 practice took 49.5 s.
- Streamlit app (app.py): profiles in SQLite with no login, upload, form dropdown, camera side, and a progress tab. It runs the same scripts as the command line.
- Coaching text: the LLM only writes words around what the checks measured. Every number in a tip must appear in its finding, and a cue must be one of my approved cues word for word, or the tip is dropped. Tested with a fake model, since there is no API key on this machine yet.
- Biomechanical reasons come from my five principles (lever length, supporting foot, kinetic chain, balance, stance geometry), written out once in biomechanics.yaml and approved by me. Code picks the principle by the words in a finding and copies its reason as written, so no model writes biomechanics. Hand height findings and rhythm have no principle yet, so they get no reason.
- Model: gpt-oss 20B, open source, run locally through Ollama. An API costs money on every upload and sends athlete results to a server, so I chose a local model. On a laptop without a separate graphics card the model runs on the CPU, so I picked a mixture-of-experts model (about 3.6B of 21B parameters used per word). Dense 27B to 32B models are several times slower on a CPU and 70B ones do not fit in 31 GB of memory.
- I compared gpt-oss 20B with Qwen3 30B-A3B on my Nov 19 findings. Both wrote six tips that passed every check. Once loaded, gpt-oss took 69 s and Qwen 90 s. gpt-oss also kept my rule's wording (neck or philtrum height). Loading a model from disk takes about 5 minutes, so the app loads it when it opens and keeps it for an hour, and writes the coaching while the replay plays.
- Speed depends on free memory more than on the model. With other programs open, only 2 to 9 GB was free, so Windows moved parts of the model to disk and it wrote 2 words a second instead of 15 to 25. The laptop's integrated graphics share the same memory, so they would not help.

## Faster pose extraction (Nov 23)
- Pose extraction was the slow part of an upload (about 10 minutes for a full Koryo at 60 fps). MediaPipe's GPU mode does not run on Windows, so it uses the CPU.
- The video is now split into 6 pieces, each run by its own process on its own CPU core. On my Nov 19 practice it took 5.7 minutes, with the same score, the same four mistakes and the same numbers.
- I also tried analysing every second frame (30 fps). The measurements matched, but the step labelling moved some boundaries by up to 2 s (steps 15 to 17 and 29 to 31), which made four false mistakes (3.2 instead of 3.6). The pause finder was tuned on 60 fps clips. So 60 fps video is analysed at 60 fps. This probably also explains part of the labelling slips on my 30 fps Brown ECTC clips. Tuning the labeller for 30 fps is still to do.

## Coaching in a coach's words (Nov 23)
- The tool measures in torso lengths and degrees, which is right for the report but not how a coach talks. Code now turns each measurement into plain words before the model sees it ("hand finished well above neck or philtrum height", "the strike came about 2 seconds after the foot landed"). The model writes from those, naming the move, what happened and what to do instead.
- Checks still apply: no number that is not in the plain-words finding, no flipped direction (above in the finding, below in the tip), only my approved cues.
- A supporting foot reading over 1.2 torso lengths (about 60 cm) is a tracking glitch, not a slide: on my Nov 18 practice the left kick read 4.71. It is no longer judged or coached. Elites move 0.19 to 0.66.
- The replay's running score now adds up every deduction so far, so it always ends on the same total as the report. Before, a deduction tied to a kick held for 0 s was never drawn and the replay showed 3.2 against 3.1.
- The app shows a progress bar for each stage of an upload, with an estimate from the video's length, and another while the coaching is written.

## Four grades and plain words on screen (Dec 1)
- The BAD grade my mentor asked for is in. A double side kick that breaks only my own rules (high kick held 0.3 s, knee locked at 165 deg) used to show MISS while the score did not move. KTA has no hold rule, so there is no official deduction. It now shows BAD in orange: wrong, but no points off. MISS is only for KTA and USATKD rules.
- On-screen notes are now in plain words, the same as the coaching ("left hip straighter than the elites", "the arm from your arc hand strike stayed straight out during the front kick"). The exact numbers stay in the report.
- The front kick check was worded as the "striking arm". KTA means the arm from the arc hand strike just before it (Koryo page: front kick while pulling back the arc hand arm). Renamed everywhere.
- The same mistake on the same move (both right front kicks) is coached once, not twice.
- Each grade pops up as its step ends, when the caption below has already moved to the next step, so the pop-up now names its own step.
- Competition clips: the replay takes a follow time (to find me past the judges in front of the camera) and hand-marked steps. A marked kick is only looked for inside its marks; if it is not found, the step is judged like any other. The replay's size now depends on the video, so a 576p competition clip is not shrunk to half size.
- Demo: my Brown ECTC R64 round, filmed from the judges' side, comes out at 3.1 on 34 of 39 steps against my judges' 3.00. These rounds also informed the kihap margin and the per-part deductions, so it is a comparison with real judges, not a blind test.
