import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
import held_eval  # noqa: E402


def run(flags):
    count, best = 0, 0
    for f in flags:
        count = held_eval.held_update(count, *f)
        best = max(best, count)
    return count, best


def test_hold_counts_only_left_gripper_off_the_table():
    held = (True, False, False)
    assert run([held] * 3) == (3, 3)
    assert run([held, (True, True, False), held]) == (1, 1)  # right gripper still on the cube
    assert run([held, (True, False, True), held]) == (1, 1)  # cube on the table
    assert run([held, (False, False, False)]) == (0, 1)  # dropped


def test_patch_is_valid_python_and_names_the_gripper_geoms():
    ast.parse(held_eval.PATCH)
    assert held_eval.LEFT in held_eval.PATCH and held_eval.RIGHT in held_eval.PATCH
    assert f"HOLD_STEPS = {held_eval.HOLD_STEPS}" in held_eval.PATCH


def test_install_patch_writes_pth(tmp_path):
    held_eval.install_patch(tmp_path)
    assert (tmp_path / "policybrake_held.pth").read_text() == "import policybrake_held\n"
    assert (tmp_path / "policybrake_held.py").exists()


def test_summary_derives_standard_success_from_max_reward():
    metrics = {
        "successes": [False, True, False],
        "max_rewards": [2.0, 4.0, 4.0],
        "per_episode": [{"seed": 1000}, {"seed": 1001}, {"seed": 1002}],
    }
    s = held_eval.summary(metrics)
    assert (s["n_held"], s["n_standard"]) == (1, 2)
    assert s["seeds"] == [1000, 1001, 1002]
