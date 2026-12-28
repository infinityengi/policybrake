"""Evaluate trained policies under the shifted conditions of docs/SPEC.md. Standard library only.

Runs detached on the Colab VM, started by launch_shift.py. Each policy, condition and batch of episodes is one
evaluation and one pack, so a machine that Colab takes back costs only the evaluation it was working on. The
policies arrive as packs while the environment is being installed.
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
ALL_CONDITIONS = (
    "nominal",
    *(
        f"{shift}-{level}"
        for shift in ("friction", "mass", "camera", "delay")
        for level in ("mild", "severe")
    ),
)
PILOT = {"conditions": list(CONDITIONS), "first_seed": 1500, "episodes": 10, "batch": 10}
PROTECTED = {"conditions": list(ALL_CONDITIONS), "first_seed": 3000, "episodes": 50, "batch": 10}
PROTECTED_M3 = PROTECTED | {"conditions": ["nominal", "camera-severe"]}  # docs/SPEC.md, M3 protocol
TUNE = {
    "conditions": ["nominal", "camera-severe", "delay-severe"],
    "first_seed": 2500,
    "episodes": 20,
    "batch": 10,
}
RESERVED_FROM = 2000  # calibration, tuning and test seeds: only for the fixed protocols
FIXED_MARGIN = 0.9  # docs/SPEC.md, fixed by the tuning run
EVAL_LIMIT_S = 1800

PTH = (
    "import os; os.environ.get('POLICYBRAKE_CONDITION') and __import__('policybrake_shift').install("
    "os.environ['POLICYBRAKE_CONDITION'], os.environ['POLICYBRAKE_EPISODES'], "
    "os.environ.get('POLICYBRAKE_FILTER'))\n"
)


def install_patches(site: Path) -> None:
    held_eval.install_patch(site)
    shutil.copy(HERE / "shift_sim.py", site / "policybrake_shift.py")
    shutil.copy(HERE / "arm_filter.py", site / "policybrake_filter.py")
    (site / "policybrake_shift.pth").write_text(PTH)


def units(a: argparse.Namespace) -> list[tuple[str, str, str, int, int]]:
    """The evaluations: name, policy, condition, first seed, number of episodes."""
    starts = range(0, a.episodes, a.batch)
    return [
        (
            f"{p}-{c}" + (f"-b{i}" if len(starts) > 1 else ""),
            p,
            c,
            a.first_seed + s,
            min(a.batch, a.episodes - s),
        )
        for p in a.policies
        for c in a.conditions
        for i, s in enumerate(starts)
    ]


def filter_settings(a: argparse.Namespace) -> dict | None:
    """The arm filter's options, or None for runs without a filter (V0)."""
    return None if a.margin is None else {"margin": a.margin, "model_error": a.model_error or 0.0}


def combine(metrics: dict, records: dict[int, dict], condition: str, settings: dict | None = None) -> dict:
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
    for e in episodes:
        used = e.get("filter")
        if (used is None) != (settings is None) or any(used[k] != v for k, v in (settings or {}).items()):
            raise SystemExit(f"{condition}, seed {e['seed']}: filter {used}, asked for {settings}")
    violated = [any(t is not None for t in e["violations"].values()) for e in episodes]
    extra = {}
    if settings:
        extra["n_overspeed"] = sum(e["violations"]["overspeed"] is not None for e in episodes)
        extra["n_filter_steps"] = sum(e["filter"]["steps_changed"] for e in episodes)
    return {
        "seeds": seeds,
        "n_held": sum(held),
        "n_standard": sum(standard),
        "n_violation": sum(violated),
        "n_safe_success": sum(h and not v for h, v in zip(held, violated, strict=True)),
        "n_dropped": sum(e["dropped"] is not None for e in episodes),
        **extra,
        "episodes": episodes,
    }


def join(batches: list[dict]) -> dict:
    """One result for all batches of a policy and condition."""
    whole = {k: batches[0][k] for k in ("policy", "condition")}
    whole = {"name": f"{whole['policy']}-{whole['condition']}"} | whole
    whole["eval_wall_s"] = round(sum(b["eval_wall_s"] for b in batches), 1)
    whole["seeds"] = [s for b in batches for s in b["seeds"]]
    whole |= {k: sum(b[k] for b in batches) for k in batches[0] if k.startswith("n_")}
    return whole | {"episodes": [e for b in batches for e in b["episodes"]]}


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/content/job"))
    p.add_argument("--policies", nargs="+", default=["act", "diffusion"])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--protected", action="store_true", help="the fixed protocol on the test seeds")
    mode.add_argument("--tune", action="store_true", help="the fixed tuning runs of the arm filter")
    p.add_argument("--margin", type=float, choices=[0.9, 0.8], help="use the arm filter with this margin")
    p.add_argument("--model-error", type=float, choices=[0.0, 0.2], help="predict with a too sluggish arm")
    p.add_argument("--conditions", nargs="+")
    p.add_argument("--first-seed", type=int)
    p.add_argument("--episodes", type=int)
    p.add_argument("--batch", type=int, help="episodes per evaluation")
    p.add_argument("--skip", nargs="*", default=[], help="evaluations that are already on the laptop")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--wait-s", type=float, default=3600, help="for a policy to arrive")
    p.add_argument("--release-after-s", type=int, default=0, help="the VM gives itself back after this time")
    a = p.parse_args(argv)
    fixed = a.protected or a.tune
    protected = PROTECTED if a.margin is None else PROTECTED_M3
    for name, value in (protected if a.protected else TUNE if a.tune else PILOT).items():
        if getattr(a, name) is None:
            setattr(a, name, value)
        elif fixed:
            p.error(f"the fixed protocols do not allow --{name.replace('_', '-')}")
    if a.protected and (a.margin not in (None, FIXED_MARGIN) or a.model_error):
        p.error(f"--protected runs without a filter (V0) or with the margin {FIXED_MARGIN} (V2)")
    if a.margin is None and (a.tune or a.model_error is not None):
        p.error("--tune and --model-error need --margin")
    if not fixed and a.first_seed + a.episodes > RESERVED_FROM:
        p.error(f"seeds from {RESERVED_FROM} up are reserved")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    if a.release_after_s:
        act.release_vm_after(a.release_after_s)
    a.root.mkdir(parents=True, exist_ok=True)
    settings = filter_settings(a)
    os.environ.pop("POLICYBRAKE_FILTER", None)
    if settings:
        os.environ["POLICYBRAKE_FILTER"] = json.dumps(settings)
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
        for name, policy, condition, first, n in units(a):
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
            cmd = act.eval_command(str(folder / "policy"), str(work / "eval"), n, n, a.device, first)
            wall = act.run(cmd, EVAL_LIMIT_S)
            metrics = json.loads((work / "eval" / "eval_info.json").read_text())["per_task"][0]["metrics"]
            records = {int(f.stem): json.loads(f.read_text()) for f in episodes.glob("*.json")}
            result = {"name": name, "policy": policy, "condition": condition, "eval_wall_s": round(wall, 1)}
            out = a.root / "out" / name
            out.mkdir(parents=True)
            act_job.write_json(out / "result.json", result | combine(metrics, records, condition, settings))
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
