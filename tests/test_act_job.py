import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

COLAB = Path(__file__).parents[1] / "scripts" / "colab"
sys.path.insert(0, str(COLAB))
import act_job  # noqa: E402

# Replaces the slow commands on the fake VM. "Training" writes checkpoints like LeRobot does.
STUB = """
FAKE_TRAIN = '''
import json, pathlib, sys, time
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
if "resume" in args:
    cfg = pathlib.Path(args["config_path"])
    c = json.loads(cfg.read_text())
    start = int((cfg.parent.parent / "training_state").read_text())
else:
    c, start = args, 0
for step in range(start + 1, int(c["steps"]) + 1):
    print(f"step:{step} loss:1.0 updt_s:0.1", flush=True)
    time.sleep(0.15)
    if step % int(c["save_freq"]) == 0:
        d = pathlib.Path(c["output_dir"], "checkpoints", f"{step:06d}")
        (d / "pretrained_model").mkdir(parents=True)
        (d / "pretrained_model" / "train_config.json").write_text(json.dumps(c))
        (d / "training_state").write_text(str(step))
        last = d.parent / "last"
        last.unlink(missing_ok=True)
        last.symlink_to(d.name)
'''
FAKE_EVAL = '''
import json, pathlib, sys
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
assert pathlib.Path(args["policy.path"], "train_config.json").exists()
out = pathlib.Path(args["output_dir"]); out.mkdir(parents=True)
per = [{"metrics": {"successes": [True, False]}}]
(out / "eval_info.json").write_text(json.dumps({"overall": {"pc_success": 50.0}, "per_task": per}))
'''
_train, _eval, _resume = train_command, eval_command, resume_command
def install_commands(device): return [[sys.executable, "-c", "print('installed')"]]
def freeze_command(): return [sys.executable, "-c", "print('torch==0')"]
def train_command(*a): return [sys.executable, "-c", FAKE_TRAIN, *_train(*a)[1:]]
def resume_command(*a): return [sys.executable, "-c", FAKE_TRAIN, *_resume(*a)[1:]]
def eval_command(*a): return [sys.executable, "-c", FAKE_EVAL, *_eval(*a)[1:]]
"""

FAKE_COLAB = """#!{python}
import json, os, pathlib, shutil, subprocess, sys, time
tmp = pathlib.Path({tmp!r}); vm = tmp / "vm"
sessions = pathlib.Path(os.environ["HOME"], ".config/colab-cli/sessions.json")
cmd, args = sys.argv[1], sys.argv[2:]
with open(tmp / "calls", "a") as f: f.write(cmd + "\\n")
local = lambda p: pathlib.Path(p.replace("/content", str(vm)))
def kill():
    pid = vm / "job/pid"
    if pid.exists(): subprocess.run(["pkill", "-KILL", "-s", pid.read_text()])
    shutil.rmtree(vm, ignore_errors=True); sessions.unlink(missing_ok=True)
if cmd == "usage":
    print("Current balance: " + os.environ.get("FAKE_BALANCE", "300.5") + " compute units"); sys.exit()
if cmd == "new":
    n = tmp / "news"; n.write_text(n.read_text() + "x" if n.exists() else "x")
    if n.read_text() == "x": print("Backend returned HTTP 503 while allocating L4."); sys.exit(1)
    if n.read_text() == "xx": print("[colab] Allocation refused (precondition failed)."); sys.exit(1)
    if n.read_text() == "xxx": print("ConnectionError: Failed to resolve the host"); sys.exit(1)
    vm.mkdir(); sessions.parent.mkdir(parents=True, exist_ok=True)
    sessions.write_text(json.dumps({{args[1]: {{"endpoint": "ep"}}}})); sys.exit()
if cmd == "stop": kill(); sys.exit()
if cmd == "sessions":
    names = json.loads(sessions.read_text()) if sessions.exists() else []
    print(*[f"[{{n}}] ep" for n in names]); sys.exit()
if not sessions.exists(): print(f"[colab] Session '{{args[1]}}' not found."); sys.exit(1)
if cmd == "exec":
    code = sys.stdin.read().replace("/content", str(vm))
    code = code.replace("time.sleep(10)", "time.sleep(0.2)")
    sys.exit(subprocess.run([sys.executable, "-c", code]).returncode)
if cmd == "upload":
    if args[2].endswith("part-000") and not (tmp / "refused").exists():
        (tmp / "refused").touch(); print("[colab] Upload failed: write timed out"); sys.exit(1)
    dest = local(args[3]); shutil.copy(args[2], dest)
    if dest.suffix == ".py":
        text = dest.read_text().replace("/content", str(vm))
        if dest.name == "act_timing.py": text = text.split("if __name__")[0] + (tmp / "stub").read_text()
        dest.write_text(text)
if cmd == "download":
    if (tmp / "lose").exists() and (tmp / "home/fetched").exists():
        (tmp / "lose").unlink(); kill(); print(f"[colab] Session '{{args[1]}}' not found."); sys.exit(1)
    if not local(args[2]).exists():
        print("[colab] Download failed: File or directory not found"); sys.exit(1)
    shutil.copy(local(args[2]), args[3])
    if "ckpt-" in args[2]: (tmp / "home/fetched").touch()
"""


def launch(tmp_path, *args, **env):
    for sub in ("home", "bin", "repo/scripts", "repo/results"):
        (tmp_path / sub).mkdir(parents=True)
    subprocess.run(["cp", "-r", str(COLAB), str(tmp_path / "repo/scripts/colab")], check=True)
    (tmp_path / "stub").write_text(STUB)
    fake = tmp_path / "bin/colab"
    fake.write_text(FAKE_COLAB.format(python=sys.executable, tmp=str(tmp_path)))
    fake.chmod(0o755)
    env = os.environ | {"HOME": str(tmp_path / "home"), "PATH": f"{fake.parent}:{os.environ['PATH']}"} | env
    cmd = [
        sys.executable,
        str(tmp_path / "repo/scripts/colab/launch_act.py"),
        "--seed",
        "3",
        "--poll-s",
        "0.5",
    ]
    small = ["--retry-s", "0", "--steps", "60", "--save-freq", "20", "--log-freq", "1", "--episodes", "2"]
    return subprocess.run([*cmd, *small, *args], env=env, capture_output=True, text=True, timeout=100)


def test_full_run_survives_a_lost_vm(tmp_path):
    (tmp_path / "lose").touch()
    p = launch(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    result = json.loads((tmp_path / "repo/results/act-seed3.json").read_text())
    assert result["vms"] == 2 and result["resumed_from"] >= 20
    assert result["overall"]["pc_success"] == 50.0 and result["successes"] == [True, False]
    out = tmp_path / "repo/.local/act/seed3"
    assert (out / "policy/train_config.json").exists() and (out / "final/packages.txt").exists()
    assert not (out / "packs").exists()
    assert not (tmp_path / "vm").exists()  # released


def test_refuses_a_low_balance(tmp_path):
    p = launch(tmp_path, FAKE_BALANCE="89.0")
    assert p.returncode != 0
    assert "new" not in (tmp_path / "calls").read_text().split()


def test_pack_round_trip_and_checksum(tmp_path):
    src = tmp_path / "000020"
    src.mkdir()
    (src / "weights").write_bytes(os.urandom(5000))
    m = act_job.pack(src, tmp_path / "packs", "ckpt-0000020", part_bytes=4096)
    assert len(m["parts"]) > 1
    act_job.unpack(tmp_path / "packs/ckpt-0000020", tmp_path / "out")
    assert (tmp_path / "out/000020/weights").read_bytes() == (src / "weights").read_bytes()
    shutil.copytree(tmp_path / "packs/ckpt-0000020", tmp_path / "again")
    (tmp_path / "packs/ckpt-0000020/part-000").write_bytes(b"broken")
    small = act_job.resplit(tmp_path / "again", tmp_path / "small", 1000)
    act_job.unpack(tmp_path / "small", tmp_path / "out3")
    assert len(small["parts"]) > len(m["parts"])
    assert (tmp_path / "out3/000020/weights").read_bytes() == (src / "weights").read_bytes()
    with pytest.raises(SystemExit, match="checksum"):
        act_job.unpack(tmp_path / "packs/ckpt-0000020", tmp_path / "out2")


def test_train_command_uses_the_seed_once():
    cmd = act_job.train_command(Path("o"), act_job.parse(["--seed", "2"]))
    assert [c for c in cmd if c.startswith("--seed=")] == ["--seed=2"]
    assert [c for c in cmd if c.startswith("--save_freq=")] == ["--save_freq=20000"]
    assert "--policy.push_to_hub=false" in cmd


def test_vm_time_limit_keeps_the_checkpoint_and_releases_the_vm(tmp_path):
    p = launch(tmp_path, "--steps", "2000", "--max-hours", "0.0025")
    assert p.returncode != 0 and "limit reached" in p.stderr
    assert list((tmp_path / "repo/.local/act/seed3/packs").glob("ckpt-*/manifest.json"))
    assert not (tmp_path / "vm").exists()
