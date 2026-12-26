"""Evaluate trained policies under the shifted conditions of docs/SPEC.md. Standard library only.

Runs detached on the Colab VM, started by launch_shift.py. Each policy and condition is one evaluation and one
pack, so a machine that Colab takes back costs only the evaluation it was working on. The policies arrive
as packs while the environment is being installed.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import act_job
import act_timing as act
import held_eval

HERE = Path(__file__).parent
CONDITIONS = ("nominal", "friction-severe", "mass-severe", "camera-severe", "delay-severe")
PROTECTED_FROM = 2000  # calibration seeds, then test seeds from 3000: not for a pilot
EVAL_LIMIT_S = 1800

PTH = (
    "import os; os.environ.get('POLICYBRAKE_CONDITION') and __import__('policybrake_shift').install("
    "os.environ['POLICYBRAKE_CONDITION'], os.environ['POLICYBRAKE_EPISODES'])\n"
)


def install_patches(site: Path) -> None:
    held_eval.install_patch(site)
    shutil.copy(HERE / "shift_sim.py", site / "policybrake_shift.py")
    (site / "policybrake_shift.pth").write_text(PTH)


def units(a: argparse.Namespace) -> list[tuple[str, str, str]]:
    return [(f"{p}-{c}", p, c) for p in a.policies for c in a.conditions]


def combine(metrics: dict, records: dict[int, dict], condition: str) -> dict:
    """Join LeRobot's scores with the patch's records, which must describe the same episodes."""
    seeds = [e["seed"] for e in metrics["per_episode"]]
    if sorted(records) != sorted(seeds):
        raise SystemExit(f"{condition}: records of seeds {sorted(records)}, expected {seeds}")
    episodes = [records[s] for s in seeds]
    held = [bool(x) for x in metrics["successes"]]
    standard = [x >= 4 for x in metrics["max_rewards"]]
    for e, h, s in zip(episodes, held, standard, strict=True):
        if (e["condition"], e["held"], e["max_reward"] >= 4) != (condition, h, s):
            raise SystemExit(f"{condition}, seed {e['seed']}: record and LeRobot disagree")
    violated = [any(t is not None for t in e["violations"].values()) for e in episodes]
    return {
        "seeds": seeds,
        "n_held": sum(held),
        "n_standard": sum(standard),
        "n_violation": sum(violated),
        "n_safe_success": sum(h and not v for h, v in zip(held, violated, strict=True)),
        "n_dropped": sum(e["dropped"] is not None for e in episodes),
        "episodes": episodes,
    }


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/content/job"))
    p.add_argument("--policies", nargs="+", default=["act", "diffusion"])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--first-seed", type=int, default=1500)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--skip", nargs="*", default=[], help="evaluations that are already on the laptop")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--wait-s", type=float, default=3600, help="for a policy to arrive")
    p.add_argument("--release-after-s", type=int, default=0, help="the VM gives itself back after this time")
    a = p.parse_args(argv)
    if a.first_seed + a.episodes > PROTECTED_FROM:
        p.error(f"seeds from {PROTECTED_FROM} up are reserved")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    if a.release_after_s:
        act.release_vm_after(a.release_after_s)
    a.root.mkdir(parents=True, exist_ok=True)
    install = act.install_commands(a.device, "diffusion")  # this package set also runs ACT
    status: dict = {"state": "running", "stage": "install", "host": act.host_block()}
    status |= {"lerobot": install[-1][-1], "device": a.device}

    def stage(name: str) -> None:
        status["stage"] = name
        act_job.write_json(a.root / "status.json", status)

    try:
        stage("install")
        status["install_s"] = round(sum(act.run(c, 900) for c in install), 1)
        frozen = subprocess.run(act.freeze_command(), capture_output=True, text=True, check=True).stdout
        status["packages"] = frozen.split()
        install_patches(next((act.VENV / "lib").glob("python3*/site-packages")))
        for name, policy, condition in units(a):
            if name in a.skip:
                continue
            folder = a.root / "policies" / policy
            if not (folder / "policy").exists():
                stage(f"waiting for policy {policy}")
                deadline = time.monotonic() + a.wait_s
                while not (folder / "manifest.json").exists():  # uploaded last
                    if time.monotonic() > deadline:
                        raise SystemExit(f"policy {policy} never arrived")
                    time.sleep(2)
                act_job.unpack(folder, folder)
            stage(name)
            work = a.root / "work" / name
            episodes = work / "episodes"
            episodes.mkdir(parents=True)
            os.environ |= {"POLICYBRAKE_CONDITION": condition, "POLICYBRAKE_EPISODES": str(episodes)}
            cmd = act.eval_command(
                str(folder / "policy"), str(work / "eval"), a.episodes, a.episodes, a.device, a.first_seed
            )
            wall = act.run(cmd, EVAL_LIMIT_S)
            metrics = json.loads((work / "eval" / "eval_info.json").read_text())["per_task"][0]["metrics"]
            records = {int(f.stem): json.loads(f.read_text()) for f in episodes.glob("*.json")}
            result = {"name": name, "policy": policy, "condition": condition, "eval_wall_s": round(wall, 1)}
            out = a.root / "out" / name
            out.mkdir(parents=True)
            act_job.write_json(out / "result.json", result | combine(metrics, records, condition))
            act_job.pack(out, a.root / "packs", f"unit-{name}")
        status["state"] = "done"
    except BaseException as e:
        status |= {"state": "failed", "error": f"{type(e).__name__}: {e}"}
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    act_job.write_json(a.root / "status.json", status)
    print("JOB", status["state"], status.get("error", ""), flush=True)
    return 0 if status["state"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
