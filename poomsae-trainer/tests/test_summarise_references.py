# Tests for the elite reference summary, on made-up rows.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from summarise_references import summarise, HIGH_KICK, TIMING


def row(clip, athlete, leg, value):
    r = {"clip": clip, "athlete": str(athlete), "leg": leg}
    for m in HIGH_KICK + TIMING:
        r[m] = str(value)
    return r


def test_range_and_median():
    refs = [row("a", 1, "right", 1), row("a", 1, "left", 2), row("b", 1, "right", 6)]
    assert summarise(refs, {})["knee_deg"] == (3, 1, 2, 6)


def test_review_leaves_out_bad_kicks():
    refs = [row("a", 1, "right", 1), row("a", 1, "left", 2), row("b", 1, "right", 100)]
    review = {"b_athlete1_right": {"skip": "all"}, "a_athlete1_left": {"skip": "timing"}}
    summary = summarise(refs, review)
    assert summary["knee_deg"] == (2, 1, 1.5, 2)    # wrong kick gone, timing-only kick kept
    assert summary["gap_s"] == (1, 1, 1, 1)         # only the fully good kick is used for timing
