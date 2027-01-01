# Tests for the coaching text checks. A fake model stands in for the real one, so no API call is made.
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from feedback import findings, write_feedback, approved_cues, reason_for, plain_words

REPORT = """   13.  19.10- 19.58s  low knife hand (L) + arc hand strike (R), forward stance, kihap
   21.  27.20- 27.66s  target punch (R into L), horse-riding stance
  step 13: MISS    hand above neck or philtrum height by 0.35 torso lengths (rule: arc hand strike ends at neck or philtrum height) (-0.1)
  step 21: MISS    hand above solar plexus height by 0.32 torso lengths (rule: target punch at solar plexus height) (-0.1)
  rhythm and tempo, work on: rhythm is flatter than the elites: moves run at about the same speed
"""


def fake_model(tips):
    """Answers like the local model would, with whatever tips the test gives it."""
    return lambda system, user: json.dumps({"tips": tips})


def test_findings_come_from_the_report_in_a_coachs_words():
    found = findings(REPORT)
    assert found[0].startswith("Step 13 (low knife hand (L) + arc hand strike")
    assert "hand finished well above neck or philtrum height" in found[0] and "torso lengths" not in found[0]
    assert "clearly above solar plexus height" in found[1]
    assert found[2].startswith("Presentation, rhythm and tempo")


def test_plain_words_for_each_kind_of_measurement():
    assert plain_words("strike 2.09 s after landing (rule: spear hand strikes as the kicking foot lands) (-0.1)") ==         "the strike came about 2 seconds after the foot landed (should be: spear hand strikes as the kicking foot lands)"
    assert plain_words("right toes turned out 0.33 torso lengths (rule: toes point forward)").startswith("right foot turned out")
    assert plain_words("supporting foot moved 4.71 torso lengths (rule: supporting foot stays put)") == ""   # a tracking glitch


def test_tips_with_made_up_numbers_flipped_directions_or_cues_are_dropped():
    cue = approved_cues()[0]
    tips = [{"finding": 0, "tip": "In the arc hand strike your hand finished too high. Bring it down to neck height.", "cue": ""},
            {"finding": 0, "tip": "Your hand was 0.35 torso lengths too high.", "cue": ""},      # a number not in the finding
            {"finding": 1, "tip": "Your punch finished below the solar plexus.", "cue": ""},       # above in the finding
            {"finding": 2, "tip": "Vary your speed.", "cue": "Kick harder."},                       # not an approved cue
            {"finding": 2, "tip": "Vary your speed between moves.", "cue": cue}]
    kept, note = write_feedback(REPORT, fake_model(tips))
    assert [t["finding"] for t in kept] == [0, 2] and "3 tip(s) dropped" in note


def test_no_local_model_means_no_coaching_but_no_crash(monkeypatch):
    import feedback
    monkeypatch.setattr(feedback, "OLLAMA", "http://localhost:9")       # nothing listens here
    kept, note = write_feedback(REPORT, feedback.ask_local_model)
    assert kept == [] and "off" in note


def test_reason_comes_from_my_principles_only_once_approved(tmp_path):
    book = tmp_path / "biomechanics.yaml"
    book.write_text("approved: false\nprinciples:\n  - {name: s, reason: Base of the kick., words: [supporting foot]}\n")
    assert reason_for("Step 2: supporting foot moved 1.06 torso lengths", book) == ""     # not approved yet
    book.write_text(book.read_text().replace("approved: false", "approved: true"))
    assert reason_for("Step 2: supporting foot moved 1.06 torso lengths", book) == "Base of the kick."
    assert reason_for("Step 21: hand above solar plexus height", book) == ""              # no principle fits


def test_screen_notes_in_plain_words():
    from feedback import plain_note
    assert plain_note("arc hand arm at 164 deg during the kick (rule: arc hand arm pulled back) (-0.1)") == \
        "the arm from your arc hand strike stayed straight out during the front kick instead of pulling back (-0.1)"
    assert plain_note("left hip 162 deg (elite 145-152)") == "left hip straighter than the elites"
    assert plain_note("rechamber 106 deg (elite 47-97)") == "rechamber looser than the elites"


def test_a_kick_that_misses_only_my_own_rules_is_still_coached():
    report = "    2.  18.40- 20.61s  double side kick (right)\n  step  2: BAD     hold 0.17 s (rule 0.3+)\n"
    assert findings(report) == ["Step 2 (double side kick (right)): kick not held long enough at the top"]


def test_the_same_mistake_on_the_same_move_is_coached_once():
    report = ("   10.  28.5- 28.9s  front kick (right)\n   14.  31.8- 32.2s  front kick (right)\n"
              "  step 10: MISS    arc hand arm at 168 deg during the kick (rule: x) (-0.1)\n"
              "  step 14: MISS    arc hand arm at 164 deg during the kick (rule: x) (-0.1)\n")
    assert findings(report) == ["Steps 10 and 14 (front kick (right)): the arm from your arc hand strike stayed "
                                "straight out during the front kick instead of pulling back (should be: x)"]
