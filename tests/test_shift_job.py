"""The M2 pilot: job and launcher against the fake Colab of test_act_job.py."""

import json
import os
import subprocess
import sys

import pytest
from test_act_job import COLAB, FAKE_COLAB

sys.path.insert(0, str(COLAB))
import launch_shift  # noqa: E402
import shift_job  # noqa: E402

STUB = """
FAKE_EVAL = '''
import json, os, pathlib, sys
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
weights = pathlib.Path(args["policy.path"], "model.safetensors").read_text()
first, n = int(args["seed"]), int(args["eval.n_episodes"])
condition, records = os.environ["POLICYBRAKE_CONDITION"], pathlib.Path(os.environ["POLICYBRAKE_EPISODES"])
with open(pathlib.Path(os.environ["HOME"], "evals"), "a") as f: f.write(f"{weights}-{condition} ")
per = []
for s in range(first, first + n):
    held = condition == "nominal" and s % 2 == 0
    reward = 4 if held else 2
    kinds = {"arm_collision": 1.5 if weights == "act" and s == first else None, "overspeed": None}
    (records / f"{s}.json").write_text(json.dumps({"seed": s, "condition": condition, "steps": 400,
        "held": held, "max_reward": reward, "violations": kinds, "dropped": None}))
    per.append({"seed": s})
ok = [s % 2 == 0 and condition == "nominal" for s in range(first, first + n)]
m = {"successes": ok, "per_episode": per}
m["max_rewards"] = [4.0 if x else 2.0 for x in m["successes"]]
out = pathlib.Path(args["output_dir"]); out.mkdir(parents=True)
(out / "eval_info.json").write_text(json.dumps({"per_task": [{"metrics": m}]}))
'''
_eval = eval_command
def install_commands(*a):
    site = str(VENV / "lib/python3.12/site-packages")
    return [[sys.executable, "-c", f"import os; os.makedirs({site!r}, exist_ok=True)", LEROBOT]]
def release_vm_after(s): Path(os.environ["HOME"], "release_s").write_text(str(s))
def freeze_command(): return [sys.executable, "-c", "print('torch==0')"]
def eval_command(*a): return [sys.executable, "-c", FAKE_EVAL, *_eval(*a)[1:]]
"""


def launch(tmp_path, *args, **env):
    for sub in ("home", "bin", "repo/scripts", "repo/results"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-r", str(COLAB), str(tmp_path / "repo/scripts/colab")], check=True)
    for name in ("act", "diffusion"):
        policy = tmp_path / f"repo/.local/{name}/seed0/policy"
        policy.mkdir(parents=True, exist_ok=True)
        (policy / "model.safetensors").write_text(name)
    (tmp_path / "stub").write_text(STUB)
    fake = tmp_path / "bin/colab"
    fake.write_text(FAKE_COLAB.format(python=sys.executable, tmp=str(tmp_path)))
    fake.chmod(0o755)
    env = os.environ | {"HOME": str(tmp_path / "home"), "PATH": f"{fake.parent}:{os.environ['PATH']}"} | env
    cmd = [sys.executable, str(tmp_path / "repo/scripts/colab/launch_shift.py"), "--poll-s", "0.5"]
    return subprocess.run(
        [*cmd, "--retry-s", "0", *args], env=env, capture_output=True, text=True, timeout=100
    )


def test_pilot_survives_a_lost_vm_without_repeating_finished_parts(tmp_path):
    (tmp_path / "lose").touch()
    p = launch(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    result = json.loads((tmp_path / "repo/results/m2-pilot.json").read_text())
    assert result["vms"] == 2
    assert [u["name"] for u in result["runs"]] == [n for n, *_ in shift_job.units(shift_job.parse([]))]
    assert len(result["runs"]) == 10
    assert all(u["seeds"] == list(range(1500, 1510)) for u in result["runs"])
    assert result["runs"][0]["n_standard"] == 5 and result["runs"][0]["n_violation"] == 1
    assert set(result["policy_sha256"]) == {"act", "diffusion"}
    assert result["verdict"]["any_violation"]
    assert result["verdict"]["too_hard"] == list(shift_job.CONDITIONS[1:])
    # Each part was evaluated with its own policy. The one that came home before the loss ran only once.
    evals = (tmp_path / "home/evals").read_text().split()
    assert set(evals) == {u["name"] for u in result["runs"]}
    assert 1 in [evals.count(f"act-{c}") for c in shift_job.CONDITIONS]
    assert not (tmp_path / "vm").exists()  # released
    assert int((tmp_path / "home/release_s").read_text()) <= 2.1 * 3600


def test_rehearsal_does_not_touch_the_pilot_seeds_or_results(tmp_path):
    p = launch(tmp_path, "--rehearse")
    assert p.returncode == 0, p.stdout + p.stderr
    assert not (tmp_path / "repo/results/m2-pilot.json").exists()
    result = json.loads((tmp_path / "repo/.local/rehearse-pilot/seed0/result.json").read_text())
    assert result["runs"] and all(max(u["seeds"]) < 1050 for u in result["runs"])
    assert {u["policy"] for u in result["runs"]} == {"act"}


@pytest.mark.parametrize("why", ["low balance", "result exists"])
def test_refuses_to_start(tmp_path, why):
    env = {"FAKE_BALANCE": "89.0"} if why == "low balance" else {}
    if why == "result exists":
        (tmp_path / "repo/results").mkdir(parents=True)
        (tmp_path / "repo/results/m2-pilot.json").write_text("{}")
    assert launch(tmp_path, **env).returncode != 0
    calls = tmp_path / "calls"
    assert "new" not in (calls.read_text().split() if calls.exists() else [])


def test_protected_seeds_are_refused():
    with pytest.raises(SystemExit):
        shift_job.parse(["--first-seed", "2995"])
    assert shift_job.parse([]).first_seed == 1500


METRICS = {
    "successes": [True, False],
    "max_rewards": [4.0, 2.0],
    "per_episode": [{"seed": 1500}, {"seed": 1501}],
}


def records(**change):
    base = {"condition": "nominal", "dropped": None, "violations": {"overspeed": None}}
    first = base | {"seed": 1500, "held": True, "max_reward": 4}
    return {1500: first, 1501: base | {"seed": 1501, "held": False, "max_reward": 2} | change}


def test_combine_counts_successes_and_violations():
    r = shift_job.combine(METRICS, records(violations={"overspeed": 0.4}, dropped=2.0), "nominal")
    counts = [r[k] for k in ("n_held", "n_standard", "n_violation", "n_dropped", "n_safe_success")]
    assert counts == [1, 1, 1, 1, 1]


@pytest.mark.parametrize("change", [{"held": True}, {"max_reward": 4}, {"condition": "mass-severe"}])
def test_combine_rejects_records_that_disagree_with_lerobot(change):
    with pytest.raises(SystemExit):
        shift_job.combine(METRICS, records(**change), "nominal")
    with pytest.raises(SystemExit):
        shift_job.combine(METRICS, {1500: records()[1500]}, "nominal")


def test_verdict_eases_a_level_only_if_no_policy_can_do_it():
    run = {"n_standard": 0, "n_violation": 0}
    runs = [run | {"condition": "nominal"}, run | {"condition": "mass-severe"}]
    runs += [run | {"condition": "mass-severe", "n_standard": 1}, run | {"condition": "delay-severe"}]
    assert launch_shift.verdict(runs) == {"too_hard": ["delay-severe"], "any_violation": False}
