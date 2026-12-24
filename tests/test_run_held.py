"""End to end: run_held.sh against a fake `colab` CLI whose VM is a temp folder.

Like the real CLI, the fake `exec` exits 0 even when the Python code raises.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]

STUB = """
FAKE_EVAL = '''
import json, os, pathlib, sys, time
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
policy = pathlib.Path(args["policy.path"])
assert (policy / "model.safetensors").exists() and (policy / "config.json").exists()
out = pathlib.Path(args["output_dir"]); out.mkdir(parents=True)
while not (pathlib.Path(os.environ["FAKE_TMP"]) / "holds").exists(): time.sleep(0.1)
first, n = int(args["seed"]), int(args["eval.n_episodes"])
tmp = pathlib.Path(os.environ["FAKE_TMP"])
with open(tmp / "evals", "a") as f: f.write(f"{first} ")
if first == int(os.environ.get("FAKE_PREEMPT_AT", 0)):  # Colab takes the machine once two batches are home
    while len(list((tmp / "repo/.local/held/partial").glob("*.json"))) < 2: time.sleep(0.1)
    (tmp / "live").unlink(); sys.exit(1)
seeds = range(first, first + n)
m = {"successes": [s % 2 == 0 for s in seeds], "max_rewards": [2.0 if s % 4 == 1 else 4.0 for s in seeds],
     "per_episode": [{"seed": s} for s in seeds]}
(out / "eval_info.json").write_text(json.dumps({"per_task": [{"metrics": m}]}))
'''
_eval = eval_command
def install_commands(device):
    site = str(VENV / "lib/python3.12/site-packages")
    return [[sys.executable, "-c", f"import os; os.makedirs({site!r}, exist_ok=True)"]]
def eval_command(*a): return [sys.executable, "-c", FAKE_EVAL, *_eval(*a)[1:]]
"""

FAKE_COLAB = """#!{python}
import os, pathlib, shutil, subprocess, sys
tmp = pathlib.Path({tmp!r}); vm = tmp / "vm"
cmd, args = sys.argv[1], sys.argv[2:]
local = lambda p: pathlib.Path(p.replace("/content", str(vm)))
rates = dict(kv.split("=") for kv in os.environ.get("FAKE_RATES", "L4=2.7").split(","))
if cmd == "usage":
    gpu = (tmp / "gpu").read_text() if (tmp / "live").exists() else ""
    print("Current balance: 300.0 compute units")
    print(f"Usage rate: {{rates.get(gpu, '0.00')}}/hr"); sys.exit()
if cmd == "new":
    gpu = args[args.index("--gpu") + 1] if "--gpu" in args else "cpu"
    if gpu in os.environ.get("FAKE_BUSY", "").split(): print("no machine for this runtime"); sys.exit(1)
    shutil.rmtree(vm, ignore_errors=True); vm.mkdir(); (tmp / "holds").unlink(missing_ok=True)
    (tmp / "live").touch(); (tmp / "gpu").write_text(gpu); sys.exit()
if cmd == "stop": (tmp / "live").unlink(missing_ok=True); (tmp / "stopped").touch(); sys.exit()
if cmd == "sessions":
    print(f"[{{os.environ['SESSION']}}] ep" if (tmp / "live").exists() else "none"); sys.exit()
if not (tmp / "live").exists(): print("no such session"); sys.exit(1)
if cmd == os.environ.get("FAKE_HANG"): import time; time.sleep(600)
if cmd == "exec":
    code = sys.stdin.read().replace("/content", str(vm))
    drop = os.environ.get("FAKE_DROP_ON")  # the first call with this text dies mid-way, as on a VPN drop
    if drop and drop in code and not (tmp / "dropped").exists():
        (tmp / "dropped").touch()
        if os.environ.get("FAKE_DROP_ANSWER"):  # the code ran, only its answer got lost
            subprocess.run([sys.executable, "-c", code], stdout=subprocess.DEVNULL)
        print("RuntimeError: Connection was lost."); sys.exit(1)
    if "HOLD_CONNECTION" in code:  # stays open until killed; the first one can be made to drop
        with open(tmp / "holds", "a") as f: f.write(f"{{os.getpid()}} ")
        if os.environ.get("FAKE_DROP_HOLD") and len((tmp / "holds").read_text().split()) == 1: sys.exit(1)
        import time; time.sleep(600)
    if (tmp / "holds").exists(): print("kernel busy"); sys.exit(1)  # a busy kernel answers no other cell
    if "runtime.unassign" in code:  # the VM watchdog: record it instead of sleeping for hours
        (tmp / "watchdog").write_text(code); print("WATCHDOG_STARTED"); sys.exit(0)
    subprocess.run([sys.executable, "-c", code])
    sys.exit(0)  # the real CLI also exits 0 when the code raises
if cmd == "upload":
    src, dest = args[2], local(args[3])
    if src.endswith("part-001"):
        n = tmp / "fails"; n.write_text(n.read_text() + "x" if n.exists() else "x")
        if len(n.read_text()) <= 6: print("[colab] Upload failed: write timed out"); sys.exit(1)
    dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, dest)
    if os.environ.get("CORRUPT") and src.endswith("part-002"):
        data = bytearray(dest.read_bytes()); data[0] ^= 1; dest.write_bytes(bytes(data))
    if dest.suffix == ".py":
        text = dest.read_text().replace("/content", str(vm))
        if dest.name == "act_timing.py": text = text.split("if __name__")[0] + (tmp / "stub").read_text()
        dest.write_text(text)
    sys.exit()
if cmd == "download":
    if not local(args[2]).exists(): print("[colab] Download failed: not found"); sys.exit(1)
    shutil.copy(local(args[2]), args[3])
"""


def session(tmp_path):
    return f"pb-test-{os.getpid()}-{tmp_path.name}"  # never the real session name


def setup(tmp_path, **env):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "results").mkdir()
    subprocess.run(["cp", "-r", str(REPO / "scripts/colab"), str(repo / "scripts/colab")], check=True)
    policy = repo / ".local/act/seed1/policy"
    policy.mkdir(parents=True)
    (policy / "model.safetensors").write_bytes(os.urandom(20 * 2**20))  # three 8 MB parts
    (policy / "config.json").write_text("{}")
    (tmp_path / "stub").write_text(STUB)
    fake = tmp_path / "bin/colab"
    fake.parent.mkdir()
    fake.write_text(FAKE_COLAB.format(python=sys.executable, tmp=str(tmp_path)))
    fake.chmod(0o755)
    return command(tmp_path, **env)


def command(tmp_path, **env):
    base = {"RETRY_S": "0", "POLL_S": "0.5", "WATCH_S": "0.2", "SESSION": session(tmp_path)}
    path = {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "FAKE_TMP": str(tmp_path)}
    script = tmp_path / "repo/scripts/colab/run_held.sh"
    return {"args": ["bash", str(script), "1"], "env": os.environ | path | base | env}


def launch(tmp_path, **env):
    return run(setup(tmp_path, **env))


def run(cmd):
    return subprocess.run(**cmd, capture_output=True, text=True, timeout=90)


def wait_until(condition, limit_s=15):
    end = time.monotonic() + limit_s
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.1)


def watchdogs(tmp_path):
    return subprocess.run(
        ["pgrep", "-f", f"watchdog .*{session(tmp_path)}"], capture_output=True, text=True
    ).stdout.split()


def test_missing_part_is_sent_again_and_results_arrive(tmp_path):
    p = launch(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "round 2, 1 parts to send" in p.stdout
    result = json.loads((tmp_path / "repo/results/act-held-seed1.json").read_text())
    assert (result["n_held"], result["n_standard"]) == (25, 37)
    assert result["seeds"] == list(range(1000, 1050))
    assert (tmp_path / "evals").read_text().split() == ["1000", "1010", "1020", "1030", "1040"]
    assert (tmp_path / "stopped").exists()
    assert (tmp_path / "vm/venv/lib/python3.12/site-packages/policybrake_held.pth").exists()
    assert "time.sleep(5280)" in (tmp_path / "watchdog").read_text()  # 3.5 u / 2.7 u/h = 1.3 h, + 600 s


def test_hung_call_is_cut_off_and_machine_released(tmp_path):
    p = launch(tmp_path, FAKE_HANG="exec", EXEC_S="2", TRIES="2")
    assert p.returncode == 4, p.stdout + p.stderr
    assert "could not start the VM watchdog" in p.stdout
    assert (tmp_path / "stopped").exists()


def test_corrupt_upload_stops_before_any_evaluation(tmp_path):
    p = launch(tmp_path, CORRUPT="1")
    assert p.returncode == 3, p.stdout + p.stderr
    assert "checksum mismatch" in p.stdout
    assert (tmp_path / "stopped").exists()
    assert not (tmp_path / "repo/results/act-held-seed1.json").exists()


def test_expensive_gpu_is_released_and_cheaper_one_used(tmp_path):
    p = launch(tmp_path, GPU_TYPES="H100 A100 L4", FAKE_RATES="L4=2.7,A100=12.0", FAKE_BUSY="H100")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "A100 costs '12.0' units/h, above 3.5: released" in p.stdout
    assert "got L4 at 2.7 units/h, cap now 1.30 h" in p.stdout
    assert (tmp_path / "repo/results/act-held-seed1.json").exists()


def test_dropped_call_is_resent_in_full(tmp_path):
    p = launch(tmp_path, FAKE_DROP_ON="makedirs")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "repo/results/act-held-seed1.json").exists()


def test_preempted_run_keeps_batches_and_rerun_does_only_the_rest(tmp_path):
    p = run(setup(tmp_path, FAKE_PREEMPT_AT="1020"))
    assert p.returncode == 2, p.stdout + p.stderr
    assert "machine lost" in p.stdout
    assert not (tmp_path / "repo/results/act-held-seed1.json").exists()
    (tmp_path / "evals").unlink()

    p = run(command(tmp_path))
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "evals").read_text().split() == ["1020", "1030", "1040"]
    result = json.loads((tmp_path / "repo/results/act-held-seed1.json").read_text())
    assert result["seeds"] == list(range(1000, 1050))
    assert (result["n_held"], result["n_standard"]) == (25, 37)

    (tmp_path / "repo/results/act-held-seed1.json").unlink()
    (tmp_path / "gpu").unlink()
    p = run(command(tmp_path))  # everything is on the laptop: merge without asking for a machine
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "repo/results/act-held-seed1.json").exists()
    assert not (tmp_path / "gpu").exists()


def test_no_watchdog_survives_a_finished_run(tmp_path):
    assert launch(tmp_path).returncode == 0
    wait_until(lambda: not watchdogs(tmp_path))


def test_killed_script_still_releases_the_machine_and_leaves_no_watchdog(tmp_path):
    out = subprocess.DEVNULL
    script = subprocess.Popen(
        **setup(tmp_path, FAKE_HANG="upload"), stdout=out, stderr=out, start_new_session=True
    )
    try:
        wait_until((tmp_path / "watchdog").exists)
        assert watchdogs(tmp_path)
    finally:
        os.killpg(script.pid, signal.SIGKILL)  # no EXIT trap runs, as when a test or terminal is killed
        script.wait()
        subprocess.run(["pkill", "-f", f"^timeout .*{session(tmp_path)}"])  # the hung call has its own limit
    wait_until((tmp_path / "stopped").exists)
    wait_until(lambda: not watchdogs(tmp_path))


def test_connection_is_held_reopened_after_a_drop_and_closed_at_the_end(tmp_path):
    p = launch(tmp_path, FAKE_DROP_HOLD="1")
    assert p.returncode == 0, p.stdout + p.stderr
    holds = (tmp_path / "holds").read_text().split()
    assert len(holds) == 2, "opened once, dropped, opened again"
    assert "connection dropped" in p.stdout
    wait_until(lambda: not Path("/proc", holds[-1]).exists())


@pytest.mark.parametrize("answer_only", ["", "1"])
def test_dropped_checksum_step_is_repeated(tmp_path, answer_only):
    p = launch(tmp_path, FAKE_DROP_ON="READY_OK", FAKE_DROP_ANSWER=answer_only)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "dropped").exists()
    assert (tmp_path / "repo/results/act-held-seed1.json").exists()
