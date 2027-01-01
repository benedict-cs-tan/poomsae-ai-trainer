# Tests for the score shown in the replay.
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
sys.path.insert(0, os.path.join(HERE, "..", "replay"))
from render_replay import accuracy_left


def test_accuracy_loses_each_deduction():
    assert round(accuracy_left([0.1, 0.1, 0.3]), 2) == 3.5


def test_accuracy_never_goes_below_zero():
    assert accuracy_left([0.3] * 20) == 0.0
