"""The ready rule of scripts/filter_check.py. The check itself needs MuJoCo and the demonstrations."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import filter_check  # noqa: E402


def rows(smooth_over=0, smooth_changed=2.0, jump100_over=1, jump32_over=15):
    return {
        "smooth": {"over": smooth_over, "of": 50, "changed_percent": smooth_changed},
        "jump100": {"over": jump100_over, "of": 50, "changed_percent": 7.0},
        "jump32": {"over": jump32_over, "of": 50, "changed_percent": 22.0},
    }


def test_exactly_at_every_limit_is_ready():
    assert filter_check.ready(rows()) == []


@pytest.mark.parametrize(
    "change, word",
    [
        ({"smooth_over": 1}, "smooth"),
        ({"smooth_changed": 2.1}, "changed"),
        ({"jump100_over": 2}, "jump100"),
        ({"jump32_over": 16}, "jump32"),
    ],
)
def test_each_limit_counts_on_its_own(change, word):
    [reason] = filter_check.ready(rows(**change))
    assert word in reason


def test_sequences_jump_between_demonstrations():
    demos = [[(i, t) for t in range(400)] for i in range(50)]
    s = filter_check.sequence(demos, 3, 100)
    assert len(s) == 400
    assert [s[0], s[99], s[100], s[399]] == [(3, 0), (3, 99), (10, 100), (24, 399)]
    assert filter_check.sequence(demos, 3, None) == demos[3]
    assert len(filter_check.sequence(demos, 3, 32)) == 400
