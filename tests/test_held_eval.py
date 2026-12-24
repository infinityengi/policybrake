import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
import act_timing  # noqa: E402
import held_eval  # noqa: E402
import held_parts  # noqa: E402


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


def part(folder, batch, first, held=True, n=10):
    data = {
        "seed": 2,
        "eval_wall_s": 5.0,
        "held_successes": [held] * n,
        "standard_successes": [True] * n,
        "seeds": list(range(first, first + n)),
        "hold_steps": 50,
    }
    (folder / f"seed2.b{batch}.json").write_text(json.dumps(data))


def test_eval_command_takes_the_first_simulator_seed():
    assert "--seed=1000" in act_timing.eval_command("p", "o", 10, 10, "cpu")
    assert "--seed=1030" in act_timing.eval_command("p", "o", 10, 10, "cpu", 1030)


def test_only_complete_batches_with_the_right_seeds_count(tmp_path):
    part(tmp_path, 0, 1000)
    part(tmp_path, 1, 1000)  # wrong seeds
    (tmp_path / "seed2.b2.json").write_text('{"seeds": [10')  # cut off
    part(tmp_path, 3, 1030, n=5)  # from a run with another batch size
    assert list(held_parts.finished(tmp_path, 2, 50, 10)) == [0]


def test_merge_waits_for_every_batch_and_keeps_seed_order(tmp_path):
    dest = tmp_path / "out.json"
    for b in (4, 3, 2, 1):
        part(tmp_path, b, 1000 + 10 * b, held=b == 1)
    assert not held_parts.merge(tmp_path, 2, 50, 10, dest)
    assert not dest.exists()
    part(tmp_path, 0, 1000, held=False)
    assert held_parts.merge(tmp_path, 2, 50, 10, dest)
    result = json.loads(dest.read_text())
    assert result["seeds"] == list(range(1000, 1050))
    assert result["held_successes"] == [False] * 10 + [True] * 10 + [False] * 30
    assert (result["n_episodes"], result["n_held"], result["n_standard"]) == (50, 10, 50)
    assert result["eval_wall_s"] == 25.0
