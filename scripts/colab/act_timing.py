"""Time a short training run (ACT or diffusion policy) and a short simulator evaluation on a Colab GPU.

Runs on the VM through `scripts/colab/run_timing.sh`. Standard library only, so the laptop can test it.
It measures cost, not quality: a policy trained for this few steps is expected to fail the task.
Every stage has a time limit. The last line is `RESULT_JSON {...}`.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

LEROBOT = "lerobot[training,aloha]==0.7.1"
DATASET = "lerobot/aloha_sim_transfer_cube_human"
DATASET_REVISION = "v3.0"
TASK = "AlohaTransferCube-v0"
FULL_STEPS = 100_000
# Colab runs Python 3.13, but labmaze (needed by the ALOHA simulator) has wheels only up to 3.12.
UV = "uv==0.14.0"
PYTHON = "3.12"
PACKAGES_AS_OF = "2026-12-21"
VENV = Path("/content/venv")
OUT = Path("/content/act_timing")
STEP_LINE = re.compile(r"\bstep:\S+.*\bupdt_s:")


def seconds_per_step(stamps: list[float], log_freq: int, skip: int = 2) -> float:
    """Median seconds per step from the times of the log lines, ignoring the first `skip` intervals."""
    gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)][skip:]
    if not gaps:
        raise ValueError(f"need more than {skip + 1} log lines, got {len(stamps)}")
    return statistics.median(gaps) / log_freq


def project_cost(s_per_step: float, steps: int, units_per_hour: float) -> dict:
    hours = s_per_step * steps / 3600
    return {"steps": steps, "hours": round(hours, 2), "units": round(hours * units_per_hour, 1)}


def install_commands(device: str, policy: str = "act") -> list[list[str]]:
    """Build a Python 3.12 environment from ready-made wheels only, as of a fixed date."""
    package = LEROBOT if policy == "act" else LEROBOT.replace("aloha]", f"aloha,{policy}]")
    backend = "cu130" if device == "cuda" else "cpu"
    uv = [sys.executable, "-m", "uv"]
    python = str(VENV / "bin" / "python")
    return [
        [sys.executable, "-m", "pip", "install", "-q", UV],
        [*uv, "venv", "--clear", "--python", PYTHON, str(VENV)],
        [*uv, "pip", "install", "--python", python, "--only-binary", ":all:", "--torch-backend", backend]
        + ["--exclude-newer", PACKAGES_AS_OF, package],
    ]


def freeze_command() -> list[str]:
    return [sys.executable, "-m", "uv", "pip", "freeze", "--python", str(VENV / "bin" / "python")]


def train_command(
    out: str, steps: int, log_freq: int, batch: int, workers: int, device: str, policy: str = "act"
) -> list[str]:
    return [
        str(VENV / "bin" / "lerobot-train"),
        f"--dataset.repo_id={DATASET}",
        f"--dataset.revision={DATASET_REVISION}",
        f"--policy.type={policy}",
        f"--policy.device={device}",
        "--policy.push_to_hub=false",
        f"--output_dir={out}",
        "--job_name=act_timing",
        "--seed=0",
        f"--steps={steps}",
        f"--batch_size={batch}",
        f"--num_workers={workers}",
        f"--log_freq={log_freq}",
        "--env_eval_freq=0",
        f"--save_freq={steps}",
        "--trackio.enable=false",
    ]


def resume_command(step_dir: str) -> list[str]:
    config = f"{step_dir}/pretrained_model/train_config.json"
    return [str(VENV / "bin" / "lerobot-train"), f"--config_path={config}", "--resume=true"]


def eval_command(
    policy: str, out: str, episodes: int, batch: int, device: str, first_seed: int = 1000
) -> list[str]:
    return [
        str(VENV / "bin" / "lerobot-eval"),
        f"--policy.path={policy}",
        f"--policy.device={device}",
        "--env.type=aloha",
        f"--env.task={TASK}",
        f"--eval.n_episodes={episodes}",
        f"--eval.batch_size={batch}",
        f"--output_dir={out}",
        f"--seed={first_seed}",
    ]


def run(cmd: list[str], limit_s: float, stamps: list[float] | None = None) -> float:
    """Run a command, echo its output, collect step-line times, and kill it at the time limit."""
    print("RUN", " ".join(cmd), flush=True)
    start = time.monotonic()
    # Colab's own Python path and notebook plotting backend must not leak into the 3.12 environment.
    clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MPLBACKEND")}
    env = {**clean, "MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "COLUMNS": "400"}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    killed = threading.Event()

    def stop():
        killed.set()
        proc.kill()

    timer = threading.Timer(limit_s, stop)
    timer.start()
    try:
        for line in proc.stdout:
            if stamps is not None and STEP_LINE.search(line):
                stamps.append(time.monotonic())
            print(line, end="", flush=True)
        code = proc.wait()
    finally:
        timer.cancel()
    if killed.is_set():
        raise SystemExit(f"stopped at the {limit_s:.0f} s limit: {cmd[0]}")
    if code != 0:
        raise SystemExit(f"{cmd[0]} exited with {code}")
    return time.monotonic() - start


def host_block() -> dict:
    query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    try:
        gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip() or None
    except FileNotFoundError:
        gpu = None
    return {
        "machine": "colab",
        "gpu": gpu,
        "cpu_logical": os.cpu_count(),
        "python": PYTHON,
    }


def release_vm_after(seconds: int) -> None:
    """The VM gives itself back after this time, even if the laptop is off."""
    code = f"import time; time.sleep({seconds}); from google.colab import runtime; runtime.unassign()"
    quiet = subprocess.DEVNULL
    subprocess.Popen([sys.executable, "-c", code], start_new_session=True, stdout=quiet, stderr=quiet)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["act", "diffusion"], default="act")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--log-freq", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--eval-batch", type=int, default=5)
    p.add_argument("--max-episode-steps", type=int, help="cut episodes short, for rehearsals only")
    p.add_argument("--also-batch", type=int, help="time a second, shorter training run at this batch size")
    p.add_argument("--release-after-s", type=int, default=0)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--units-per-hour", type=float, default=2.73)
    a = p.parse_args(argv)
    if a.release_after_s:
        release_vm_after(a.release_after_s)

    package = install_commands(a.device, a.policy)[-1][-1]
    result: dict = {"host": host_block(), "lerobot": package, "dataset": f"{DATASET}@{DATASET_REVISION}"}
    result |= {"policy": a.policy, "batch": a.batch, "device": a.device}
    print("HOST", json.dumps(result["host"]), flush=True)
    out = OUT
    status = 1
    try:
        result["install_s"] = round(sum(run(c, 900) for c in install_commands(a.device, a.policy)), 1)
        stamps: list[float] = []
        workers = min(8, os.cpu_count() or 2)
        cmd = train_command(str(out / "train"), a.steps, a.log_freq, a.batch, workers, a.device, a.policy)
        result["train_wall_s"] = round(run(cmd, 1800, stamps), 1)
        result["s_per_step"] = round(seconds_per_step(stamps, a.log_freq), 4)
        result["full_run"] = project_cost(result["s_per_step"], FULL_STEPS, a.units_per_hour)
        policy = out / "train" / "checkpoints" / "last" / "pretrained_model"
        result["checkpoint_mb"] = round(sum(f.stat().st_size for f in policy.rglob("*") if f.is_file()) / 1e6)
        eval_batch = min(a.eval_batch, a.episodes)
        cmd = eval_command(str(policy), str(out / "eval"), a.episodes, eval_batch, a.device)
        if a.max_episode_steps:
            cmd.append(f"--eval.max_episode_steps={a.max_episode_steps}")
        wall = run(cmd, 900)
        result["eval"] = {"episodes": a.episodes, "wall_s": round(wall, 1), "batch": eval_batch}
        status = 0
        if a.also_batch:  # last, so running out of memory here cannot cost the main result
            result["also"] = {"batch": a.also_batch}
            stamps = []
            cmd = train_command(str(out / "also"), 600, a.log_freq, a.also_batch, workers, a.device, a.policy)
            try:
                run(cmd, 900, stamps)
                s_per_step = round(seconds_per_step(stamps, a.log_freq), 4)
                cost = project_cost(s_per_step, FULL_STEPS, a.units_per_hour)
                result["also"] |= {"s_per_step": s_per_step, "full_run": cost}
            except SystemExit as e:
                result["also"]["error"] = str(e)
    except SystemExit as e:
        result["error"] = str(e)
    print("RESULT_JSON", json.dumps(result), flush=True)
    return status


if __name__ == "__main__":
    code = main(sys.argv[1:])
    if code:
        raise SystemExit(code)
