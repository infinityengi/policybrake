"""The M2 pilot: job and launcher against the fake Colab of test_act_job.py."""

import hashlib
import json
import os
import re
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
with open(pathlib.Path(os.environ["HOME"], "batches"), "a") as f: f.write(f"{weights}-{condition}-{first} ")
per = []
for s in range(first, first + n):
    held = condition == "nominal" and s % 2 == 0
    reward = 4 if held else 2
    kinds = {"arm_collision": 1.5 if weights == "act" and s == first else None, "overspeed": None}
    record = {"seed": s, "condition": condition, "steps": 400,
        "held": held, "max_reward": reward, "violations": kinds, "dropped": None}
    if os.environ.get("POLICYBRAKE_FILTER"):
        record["filter"] = json.loads(os.environ["POLICYBRAKE_FILTER"]) | {"steps_changed": 3}
    (records / f"{s}.json").write_text(json.dumps(record))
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


def pilot_result(tmp_path, **sha):
    """The launcher only accepts the two policies of the pilot."""
    known = {n: hashlib.sha256(n.encode()).hexdigest() for n in ("act", "diffusion")} | sha
    (tmp_path / "repo/results").mkdir(parents=True, exist_ok=True)
    (tmp_path / "repo/results/m2-pilot.json").write_text(json.dumps({"policy_sha256": known}))


def test_protected_run_survives_a_lost_vm_and_joins_its_batches(tmp_path):
    pilot_result(tmp_path)
    (tmp_path / "lose").touch()
    p = launch(tmp_path, "--protected")
    assert p.returncode == 0, p.stdout + p.stderr
    result = json.loads((tmp_path / "repo/results/m2-protected.json").read_text())
    assert result["vms"] == 2 and "verdict" not in result
    cells = [(u["policy"], u["condition"]) for u in result["runs"]]
    assert cells == [(p, c) for p in ("act", "diffusion") for c in shift_job.ALL_CONDITIONS]
    for u in result["runs"]:
        assert u["name"] == f"{u['policy']}-{u['condition']}"
        assert u["seeds"] == [e["seed"] for e in u["episodes"]] == list(range(3000, 3050))
    nominal = result["runs"][0]
    assert (nominal["n_held"], nominal["n_violation"], nominal["n_safe_success"]) == (25, 5, 20)
    # What was fetched before the loss is not evaluated again. Unfetched batches of the lost VM are.
    ran = (tmp_path / "home/batches").read_text().split()
    assert len(set(ran)) == 90
    before = re.findall(r"fetched unit-(\S+)-b(\d):", p.stdout.split("VM lost")[0])
    assert before
    assert all(ran.count(f"{cell}-{3000 + 10 * int(i)}") == 1 for cell, i in before)
    assert not (tmp_path / "vm").exists()


def test_protected_filter_runs_pair_with_m2_and_leave_its_result_alone(tmp_path):
    pilot_result(tmp_path)
    m2 = tmp_path / "repo/results/m2-protected.json"
    m2.write_text("M2")
    p = launch(tmp_path, "--protected", "--margin", "0.9")
    assert p.returncode == 0, p.stdout + p.stderr
    assert m2.read_text() == "M2"
    result = json.loads((tmp_path / "repo/results/m3-protected-m90.json").read_text())
    assert result["filter"] == {"margin": 0.9, "model_error": 0.0} and "verdict" not in result
    cells = [(u["policy"], u["condition"]) for u in result["runs"]]
    assert cells == [(p, c) for p in ("act", "diffusion") for c in ("nominal", "camera-severe")]
    assert all(u["seeds"] == list(range(3000, 3050)) for u in result["runs"])
    assert all(u["n_filter_steps"] == 150 for u in result["runs"])
    batches = [m.name for m in (tmp_path / "repo/.local").glob("protected*")]
    assert batches == ["protected-m90"]  # never M2's folder, whose finished batches have no filter


@pytest.mark.parametrize("why", ["another policy", "no pilot"])
def test_protected_run_needs_the_policies_of_the_pilot(tmp_path, why):
    if why == "another policy":
        pilot_result(tmp_path, diffusion="0" * 64)
    p = launch(tmp_path, "--protected")
    assert p.returncode != 0 and "pilot" in p.stderr
    calls = tmp_path / "calls"
    assert "new" not in (calls.read_text().split() if calls.exists() else [])


def test_protected_and_rehearsal_exclude_each_other(tmp_path):
    p = launch(tmp_path, "--protected", "--rehearse")
    assert p.returncode == 2 and "not allowed with" in p.stderr


def test_rehearsal_does_not_touch_the_pilot_seeds_or_results(tmp_path):
    p = launch(tmp_path, "--rehearse")
    assert p.returncode == 0, p.stdout + p.stderr
    assert not (tmp_path / "repo/results/m2-pilot.json").exists()
    result = json.loads((tmp_path / "repo/.local/rehearse-pilot/seed0/result.json").read_text())
    assert result["runs"] and all(max(u["seeds"]) < 1050 for u in result["runs"])
    assert {u["policy"] for u in result["runs"]} == {"act"}
    assert all(u["seeds"] == [1000, 1001] for u in result["runs"])
    assert len((tmp_path / "home/evals").read_text().split()) == 4  # batches of one, to rehearse joining them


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


def test_protected_mode_is_the_fixed_protocol():
    a = shift_job.parse(["--protected"])
    units = shift_job.units(a)
    assert len(units) == len({u[0] for u in units}) == 90
    assert units[0] == ("act-nominal-b0", "act", "nominal", 3000, 10)
    assert units[4] == ("act-nominal-b4", "act", "nominal", 3040, 10)
    for change in ("--first-seed 3000", "--episodes 10", "--batch 5", "--conditions nominal"):
        with pytest.raises(SystemExit):
            shift_job.parse(["--protected", *change.split()])


def test_a_single_batch_keeps_the_plain_name():
    assert shift_job.units(shift_job.parse([]))[0] == ("act-nominal", "act", "nominal", 1500, 10)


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


def test_tuning_mode_is_fixed_and_uses_only_its_own_seeds():
    a = shift_job.parse(["--tune", "--margin", "0.9"])
    units = shift_job.units(a)
    assert len(units) == len({u[0] for u in units}) == 12
    assert list(dict.fromkeys(u[2] for u in units)) == ["nominal", "camera-severe", "delay-severe"]
    assert {s for u in units for s in range(u[3], u[3] + u[4])} == set(range(2500, 2520))
    for change in ("--first-seed 2500", "--episodes 10", "--batch 5", "--conditions nominal"):
        with pytest.raises(SystemExit):
            shift_job.parse(["--tune", "--margin", "0.9", *change.split()])


@pytest.mark.parametrize(
    "args",
    [
        "--tune",
        "--model-error 0.2",
        "--protected --margin 0.8",
        "--protected --margin 0.9 --model-error 0.2",
        "--protected --margin 0.9 --first-seed 3000",
        "--protected --margin 0.9 --conditions nominal",
        "--protected --tune --margin 0.9",
        "--tune --margin 0.7",
        "--first-seed 2500 --margin 0.9",
    ],
)
def test_filter_options_that_make_no_sense_are_refused(args):
    with pytest.raises(SystemExit):
        shift_job.parse(args.split())


SETTINGS = {"margin": 0.9, "model_error": 0.0}


def filtered(**change):
    return {s: r | {"filter": SETTINGS | {"steps_changed": 3} | change} for s, r in records().items()}


def test_combine_needs_a_filter_exactly_when_one_was_asked_for():
    r = shift_job.combine(METRICS, filtered(), "nominal", SETTINGS)
    assert (r["n_overspeed"], r["n_filter_steps"]) == (0, 6)
    assert "n_overspeed" not in shift_job.combine(METRICS, records(), "nominal")  # V0 results keep their form
    for bad, settings in [(records(), SETTINGS), (filtered(margin=0.8), SETTINGS), (filtered(), None)]:
        with pytest.raises(SystemExit, match="filter"):
            shift_job.combine(METRICS, bad, "nominal", settings)


def test_an_inherited_filter_setting_does_not_reach_a_run_without_filter(tmp_path):
    p = launch(tmp_path, "--rehearse", POLICYBRAKE_FILTER=json.dumps(SETTINGS))
    assert p.returncode == 0, p.stdout + p.stderr


def test_tuning_survives_a_lost_vm_and_keeps_the_margins_apart(tmp_path):
    pilot_result(tmp_path)
    (tmp_path / "lose").touch()
    p = launch(tmp_path, "--tune", "--margin", "0.9")
    assert p.returncode == 0, p.stdout + p.stderr
    first = tmp_path / "repo/results/m3-tune-m90.json"
    result = json.loads(first.read_text())
    assert result["vms"] == 2 and result["filter"] == SETTINGS
    assert result["verdict"] == {"overspeed_episodes": 0, "of": 120, "keep": True}
    assert len(result["runs"]) == 6
    assert all(u["seeds"] == list(range(2500, 2520)) for u in result["runs"])
    ran = (tmp_path / "home/batches").read_text().split()
    before = re.findall(r"fetched unit-(\S+)-b(\d):", p.stdout.split("VM lost")[0])
    assert before and all(ran.count(f"{cell}-{2500 + 10 * int(i)}") == 1 for cell, i in before)

    kept = first.read_text()
    p = launch(tmp_path, "--tune", "--margin", "0.8")
    assert p.returncode == 0, p.stdout + p.stderr
    assert len((tmp_path / "home/batches").read_text().split()) == len(ran) + 12
    assert first.read_text() == kept
    result = json.loads((tmp_path / "repo/results/m3-tune-m80.json").read_text())
    assert result["filter"]["margin"] == 0.8


def test_the_wrong_model_check_has_its_own_result_and_no_verdict(tmp_path):
    pilot_result(tmp_path)
    p = launch(tmp_path, "--tune", "--margin", "0.9", "--model-error", "0.2")
    assert p.returncode == 0, p.stdout + p.stderr
    result = json.loads((tmp_path / "repo/results/m3-tune-m90-e20.json").read_text())
    assert result["filter"] == {"margin": 0.9, "model_error": 0.2} and "verdict" not in result


def test_rehearsal_with_the_filter_is_separate(tmp_path):
    p = launch(tmp_path, "--rehearse", "--margin", "0.9")
    assert p.returncode == 0, p.stdout + p.stderr
    result = json.loads((tmp_path / "repo/.local/rehearse-filter/seed0/result.json").read_text())
    assert all(u["seeds"] == [1000, 1001] and u["n_filter_steps"] == 6 for u in result["runs"])


@pytest.mark.parametrize(
    "args",
    [
        "--tune",
        "--margin 0.9",
        "--protected --margin 0.8",
        "--protected --margin 0.9 --model-error 0.2",
        "--rehearse --model-error 0.2",
    ],
)
def test_launcher_refuses_filter_options_that_make_no_sense(tmp_path, args):
    pilot_result(tmp_path)
    assert launch(tmp_path, *args.split()).returncode == 2


@pytest.mark.parametrize("why", ["another policy", "low balance"])
def test_tuning_refuses_to_start(tmp_path, why):
    pilot_result(tmp_path, **({"act": "0" * 64} if why == "another policy" else {}))
    env = {"FAKE_BALANCE": "89.0"} if why == "low balance" else {}
    p = launch(tmp_path, "--tune", "--margin", "0.9", **env)
    assert p.returncode == 1 and why.split()[-1] in p.stderr
    calls = tmp_path / "calls"
    assert "new" not in (calls.read_text().split() if calls.exists() else [])


@pytest.mark.parametrize("n, keep", [(6, True), (7, False)])
def test_tuning_verdict_follows_the_rule_of_the_design(n, keep):
    runs = [{"n_overspeed": n - 1, "seeds": [0] * 60}, {"n_overspeed": 1, "seeds": [0] * 60}]
    assert launch_shift.tuning_verdict(runs) == {"overspeed_episodes": n, "of": 120, "keep": keep}
