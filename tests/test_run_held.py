"""End to end: run_held.sh against a fake `colab` CLI whose VM is a temp folder.

Like the real CLI, the fake `exec` exits 0 even when the Python code raises.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).parents[1]

STUB = """
FAKE_EVAL = '''
import json, pathlib, sys
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
policy = pathlib.Path(args["policy.path"])
assert (policy / "model.safetensors").exists() and (policy / "config.json").exists()
out = pathlib.Path(args["output_dir"]); out.mkdir(parents=True)
m = {"successes": [True, False, False], "max_rewards": [4.0, 4.0, 2.0],
     "per_episode": [{"seed": 1000}, {"seed": 1001}, {"seed": 1002}]}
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
    vm.mkdir(exist_ok=True); (tmp / "live").touch(); (tmp / "gpu").write_text(gpu); sys.exit()
if cmd == "stop": (tmp / "live").unlink(missing_ok=True); (tmp / "stopped").touch(); sys.exit()
if cmd == "sessions": print("[pb-held] ep" if (tmp / "live").exists() else "none"); sys.exit()
if cmd == os.environ.get("FAKE_HANG"): import time; time.sleep(600)
if cmd == "exec":
    code = sys.stdin.read().replace("/content", str(vm))
    drop = os.environ.get("FAKE_DROP_ON")  # the first call with this text dies mid-way, as on a VPN drop
    if drop and drop in code and not (tmp / "dropped").exists():
        (tmp / "dropped").touch(); print("RuntimeError: Connection was lost."); sys.exit(1)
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


def launch(tmp_path, **env):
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
    env = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "RETRY_S": "0", "POLL_S": "0.5"} | env
    script = repo / "scripts/colab/run_held.sh"
    return subprocess.run(["bash", str(script), "1"], env=env, capture_output=True, text=True, timeout=90)


def test_missing_part_is_sent_again_and_results_arrive(tmp_path):
    p = launch(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "round 2, 1 parts to send" in p.stdout
    result = json.loads((tmp_path / "repo/results/act-held-seed1.json").read_text())
    assert (result["n_held"], result["n_standard"]) == (1, 2)
    assert (tmp_path / "stopped").exists()
    assert (tmp_path / "vm/venv/lib/python3.12/site-packages/policybrake_held.pth").exists()
    assert "time.sleep(5280)" in (tmp_path / "watchdog").read_text()  # 3.5 u / 2.7 u/h = 1.3 h, + 600 s


def test_hung_call_is_cut_off_and_machine_released(tmp_path):
    p = launch(tmp_path, FAKE_HANG="exec", CALL_S="2", TRIES="2")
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
