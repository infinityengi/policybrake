import fcntl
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
import launch_act  # noqa: E402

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
def install_commands(*a): return [[sys.executable, "-c", "print('installed')", LEROBOT]]
def release_vm_after(s): Path(os.environ["HOME"], "release_s").write_text(str(s))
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
    (tmp / "busy").touch()
    done = subprocess.run([sys.executable, "-c", code]).returncode
    (tmp / "busy").unlink(missing_ok=True)
    sys.exit(done)
if cmd == "upload":
    if "/resume/part-" in args[3]:
        with open(tmp / "held", "a") as f: f.write("yes " if (tmp / "busy").exists() else "no ")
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
    if "ckpt-" in args[2] or "unit-" in args[2]: (tmp / "home/fetched").touch()
"""


def launch(tmp_path, *args, **env):
    for sub in ("home", "bin", "repo/scripts", "repo/results"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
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
    # The checkpoint upload can take over an hour; VMs without a connection were lost after 26-34 minutes.
    assert (tmp_path / "held").read_text().split()[-1] == "yes"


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


def test_diffusion_run_survives_a_lost_vm(tmp_path):
    (tmp_path / "lose").touch()
    p = launch(tmp_path, "--policy", "diffusion")
    assert p.returncode == 0, p.stdout + p.stderr
    result = json.loads((tmp_path / "repo/results/diffusion-seed3.json").read_text())
    assert result["policy"] == "diffusion" and result["vms"] == 2
    out = tmp_path / "repo/.local/diffusion/seed3"
    config = json.loads((out / "policy/train_config.json").read_text())
    assert config["policy.type"] == "diffusion"
    assert not (tmp_path / "repo/results/act-seed3.json").exists()
    # The VM gives itself back shortly after the launcher's last limit.
    assert 11.5 * 3600 < int((tmp_path / "home/release_s").read_text()) <= 11.7 * 3600


def test_diffusion_train_command_and_limits():
    a = act_job.parse(["--seed", "0", "--policy", "diffusion", "--train-arg=--policy.down_dims=[64,128]"])
    cmd = act_job.train_command(Path("o"), a)
    assert "--policy.type=diffusion" in cmd and "--job_name=diffusion_seed0" in cmd
    assert "--batch_size=8" in cmd and "--steps=100000" in cmd
    assert cmd[-1] == "--policy.down_dims=[64,128]"
    # 100,000 steps at the measured 0.286 s take 7.9 h.
    assert a.train_limit_s == 9 * 3600
    assert act_job.parse(["--seed", "0"]).train_limit_s == 4.5 * 3600
    assert launch_act.parse(["--seed", "0", "--policy", "diffusion"])[0].max_hours == 9.5
    act = launch_act.parse(["--seed", "0"])[0]
    assert (act.max_hours, act.tag) == (4.4, "act")


def test_only_the_final_checkpoint_is_packed_without_optimizer_state(tmp_path):
    ckpts = tmp_path / "checkpoints"
    packer = act_job.Packer(ckpts, tmp_path / "packs", final_step=40)
    for step in ("000020", "000040"):
        for part in ("pretrained_model", "training_state"):
            (ckpts / step / part).mkdir(parents=True)
            (ckpts / step / part / "data").write_text(step)
        (ckpts / "last").unlink(missing_ok=True)
        (ckpts / "last").symlink_to(step)
        packer.poll()
        act_job.unpack(tmp_path / f"packs/ckpt-0{step}", tmp_path / "out")
    assert (tmp_path / "out/000020/training_state/data").exists()
    assert (tmp_path / "out/000040/pretrained_model/data").read_text() == "000040"
    assert not (tmp_path / "out/000040/training_state").exists()


def fake_download(monkeypatch, tmp_path):
    monkeypatch.setattr(launch_act, "REPO", tmp_path)
    monkeypatch.setattr(launch_act, "colab", lambda *a, **k: Path(a[4]).write_bytes(b"x"))
    run = launch_act.Run(*launch_act.parse(["--seed", "0", "--max-hours", "1"]))
    part = {"bytes": 1, "sha256": act_job.hashlib.sha256(b"x").hexdigest()}
    parts = [part | {"file": f"part-{i:03d}"} for i in range(3)]
    return run, {"name": "ckpt-0000040", "parts": parts}


def test_time_limit_also_holds_during_a_long_download(tmp_path, monkeypatch):
    run, manifest = fake_download(monkeypatch, tmp_path)
    run.tick = launch_act.time.monotonic() - 3601
    with pytest.raises(SystemExit, match="limit reached"):
        run.fetch(manifest)
    assert len(list((run.packs / "ckpt-0000040").glob("part-*"))) == 1


def test_a_fetched_checkpoint_replaces_older_and_unfinished_ones(tmp_path, monkeypatch):
    run, manifest = fake_download(monkeypatch, tmp_path)
    run.tick = launch_act.time.monotonic()
    (run.packs / "ckpt-0000010").mkdir()
    (run.packs / "ckpt-0000010/manifest.json").write_text("{}")
    (run.packs / "ckpt-0000020").mkdir()  # cut off by a lost VM: no manifest
    run.fetch(manifest)
    assert [d.name for d in run.packs.iterdir()] == ["ckpt-0000040"]


def test_waiting_for_a_machine_does_not_count_as_vm_time(tmp_path, monkeypatch):
    run, _ = fake_download(monkeypatch, tmp_path)
    monkeypatch.setattr(launch_act, "colab", lambda *a, **k: "")
    monkeypatch.setattr(run, "session", lambda: None)
    run.tick = launch_act.time.monotonic() - 9 * 3600
    run.new_vm()
    run.spend()
    assert run.state["vm_s"] < 60


def test_a_hung_vm_command_is_cut_off_and_sent_again(tmp_path, monkeypatch):
    run, _ = fake_download(monkeypatch, tmp_path)
    limits = []

    def hangs_once(*args, limit_s=600, **kwargs):
        limits.append(limit_s)
        if len(limits) == 1:
            raise launch_act.CommandFailed("colab exec took over 90 s")

    monkeypatch.setattr(launch_act, "colab", hangs_once)
    monkeypatch.setattr(launch_act.time, "sleep", lambda s: None)
    run.vm_exec("print()")
    assert limits == [90, 90]


def test_start_sent_twice_starts_one_job(tmp_path):
    (tmp_path / "job").mkdir()
    (tmp_path / "act_job.py").write_text("import time; print('ran', flush=True); time.sleep(3)")
    code = launch_act.START.format(args=[]).replace("/content", str(tmp_path))
    first, second = (
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout for _ in range(2)
    )
    assert first == second and first.startswith("STARTED")


def test_a_second_launcher_for_the_same_run_refuses_to_start(tmp_path):
    folder = tmp_path / "repo/.local/act/seed3"
    folder.mkdir(parents=True)
    with open(folder / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = launch(tmp_path)
    assert p.returncode != 0 and "already running" in p.stderr
    # Not even "stop": it would release the VM of the first launcher.
    assert not {"new", "stop"} & set((tmp_path / "calls").read_text().split())


def test_a_slow_download_pauses_to_look_for_news_and_goes_on_later(tmp_path, monkeypatch):
    run, manifest = fake_download(monkeypatch, tmp_path)
    got = []
    monkeypatch.setattr(
        launch_act, "colab", lambda *a, **k: (got.append(a[3][-8:]), Path(a[4]).write_bytes(b"x"))
    )
    monkeypatch.setattr(launch_act, "FETCH_SLICE_S", 0)
    assert [run.fetch(manifest) for _ in range(3)] == [False, False, True]
    assert got == ["part-000", "part-001", "part-002"]
    assert act_job.PART_BYTES <= 8 * 1024 * 1024  # the parts are what a bad line has to get through


def test_scores_are_fetched_before_the_large_policy(tmp_path, monkeypatch):
    run, ckpt = fake_download(monkeypatch, tmp_path)
    got = []
    monkeypatch.setattr(launch_act, "colab", lambda *a, **k: (got.append(a[3]), Path(a[4]).write_bytes(b"x")))
    monkeypatch.setattr(launch_act, "FETCH_SLICE_S", 0)
    final = ckpt | {"name": "final"}
    probe = {"tail": "", "alive": False, "status": {"state": "done"}, "packs": [ckpt, final]}
    monkeypatch.setattr(run, "probe", lambda: probe)
    assert run.follow()["state"] == "done"
    assert [g.split("/")[-2] for g in got] == ["final"] * 3 + ["ckpt-0000040"] * 3
    assert json.loads((run.dir / "status.json").read_text()) == {"state": "done"}


@pytest.mark.parametrize("why", ["finished", "no news"])
def test_a_vm_that_may_hold_a_finished_policy_is_kept_longer(tmp_path, monkeypatch, why):
    run, _ = fake_download(monkeypatch, tmp_path)
    if why == "finished":
        run.state["finished"] = True
    else:
        run.seen -= 3600
    now = launch_act.time.monotonic
    run.tick = now() - 2 * 3600
    run.spend()  # over the normal limit of 1 h
    run.tick = now() - launch_act.GRACE_HOURS * 3600
    with pytest.raises(SystemExit, match="limit reached"):
        run.spend()


def test_scores_of_a_lost_policy_are_kept_apart_from_the_next_vm(tmp_path, monkeypatch):
    run, _ = fake_download(monkeypatch, tmp_path)
    monkeypatch.setattr(launch_act, "colab", lambda *a, **k: "")
    monkeypatch.setattr(run, "session", lambda: None)
    run.state |= {"vms": 1, "finished": True}
    (run.packs / "final").mkdir()
    (run.packs / "final/manifest.json").write_text("{}")
    run.new_vm()
    assert not (run.packs / "final").exists() and not run.state["finished"]
    assert (run.dir / "lost-final-1/manifest.json").exists()


def test_an_existing_result_is_never_overwritten(tmp_path):
    (tmp_path / "repo/results").mkdir(parents=True)
    (tmp_path / "repo/results/act-seed3.json").write_text("{}")
    p = launch(tmp_path)
    assert p.returncode != 0 and "already exists" in p.stderr
    assert "new" not in (tmp_path / "calls").read_text().split()


def test_an_old_connection_is_replaced_because_it_may_hang_unnoticed(tmp_path, monkeypatch):
    run, _ = fake_download(monkeypatch, tmp_path)
    popen = subprocess.Popen
    monkeypatch.setattr(launch_act.subprocess, "Popen", lambda cmd, **k: popen(["sleep", "60"], **k))
    assert run.connect()
    first = run.line
    assert not run.connect() and run.line is first  # still new
    run.line_since -= launch_act.RECONNECT_S
    assert run.connect() and run.line is not first
    assert first.poll() is not None
    run.line.kill()
    run.line.wait()
