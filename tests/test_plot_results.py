import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plot_results  # noqa: E402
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


def write_run(folder, seed, standard, held=None, rescored=None):
    m1 = {"overall": {"n_success": sum(standard), "n_episodes": len(standard)}, "successes": standard}
    (folder / f"act-seed{seed}.json").write_text(json.dumps(m1))
    if held is not None:
        run = {"held_successes": held, "standard_successes": rescored or standard}
        (folder / f"act-held-seed{seed}.json").write_text(json.dumps(run))


def test_held_rows_are_pooled_only_when_every_seed_is_scored(tmp_path):
    write_run(tmp_path, 0, [True, True], held=[True, False])
    write_run(tmp_path, 1, [True, False])
    assert plot_results.load_held(tmp_path) == [("seed 0", 1, 2)]
    write_run(tmp_path, 1, [True, False], held=[True, False])
    assert plot_results.load_held(tmp_path) == [("seed 0", 1, 2), ("seed 1", 1, 2), ("pooled", 2, 4)]
    assert plot_results.load(tmp_path)[-1] == ("pooled", 3, 4)  # held files are not counted as baseline runs


def test_mismatches_with_m1_are_listed_by_simulator_seed(tmp_path):
    write_run(tmp_path, 0, [True, False, True], held=[True, False, False], rescored=[True, True, True])
    write_run(tmp_path, 1, [True, False, True], held=[True, False, False])
    assert plot_results.mismatches(tmp_path) == {0: [1001], 1: []}


def test_figure_draws_held_series_when_given():
    rows = [("seed 0", 3, 4), ("pooled", 3, 4)]
    assert "held transfer" not in plot_results.svg(rows)
    both = plot_results.svg(rows, [("seed 0", 1, 4), ("pooled", 1, 4)])
    assert "held transfer" in both and "25.0%" in both and "75.0%" in both
