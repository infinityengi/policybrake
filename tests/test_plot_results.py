import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_results import clopper_pearson, svg  # noqa: E402


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [(107, 150, 0.6337, 0.7836), (38, 50, 0.6183, 0.8694), (0, 10, 0.0, 0.3085), (10, 10, 0.6915, 1.0)],
)
def test_clopper_pearson_matches_reference_values(k, n, low, high):
    lo, hi = clopper_pearson(k, n)
    assert lo == pytest.approx(low, abs=1e-3)
    assert hi == pytest.approx(high, abs=1e-3)


def test_svg_has_one_point_per_row():
    out = svg([("seed 0", 33, 50), ("pooled", 33, 50)])
    assert out.count("<circle") == 2
    assert "33/50" in out
