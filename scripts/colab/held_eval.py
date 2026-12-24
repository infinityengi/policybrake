"""Score trained ACT policies with the stricter held-transfer rule, on a Colab VM. Standard library only.

Started detached by `scripts/colab/run_held.sh`. It installs the pinned environment, adds a small patch to
gym-aloha in that environment (below), then evaluates each policy once its upload is marked ready.
Each batch of episodes is its own evaluation and result file, so a machine Colab takes back loses one batch.

The patch keeps the simulator's reward unchanged, so `max_rewards == 4` still gives the standard success, and
the trajectory up to the first reward-4 step is identical to a standard run. It changes only when an episode
ends: at a held transfer (`held_update`) or at the 400-step limit, instead of at the first reward-4 step.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import act_timing as act
from held_parts import batches

ROOT = Path("/content/held")
HOLD_STEPS = 50  # 1 s at 50 Hz
LEFT = "vx300s_left/10_left_gripper_finger"
RIGHT = "vx300s_right/10_right_gripper_finger"


def held_update(count: int, touch_left: bool, touch_right: bool, touch_table: bool) -> int:
    """Consecutive steps with the cube in the left gripper only, off the table."""
    return count + 1 if touch_left and not touch_right and not touch_table else 0


PATCH = f'''
import gym_aloha.env as _env

HOLD_STEPS = {HOLD_STEPS}
_step, _reset = _env.AlohaEnv.step, _env.AlohaEnv.reset


def _touch(pairs, geom):
    return ("red_box", geom) in pairs or (geom, "red_box") in pairs


def step(self, action):
    observation, reward, _, truncated, info = _step(self, action)
    physics = self._env.physics
    pairs = set()
    for i in range(physics.data.ncon):
        c = physics.data.contact[i]
        pairs.add((physics.model.id2name(c.geom1, "geom"), physics.model.id2name(c.geom2, "geom")))
    strict = _touch(pairs, "{LEFT}") and not _touch(pairs, "{RIGHT}") and not _touch(pairs, "table")
    self._held = getattr(self, "_held", 0) + 1 if strict else 0
    held = self._held >= HOLD_STEPS
    info["is_success"] = held
    return observation, reward, held, truncated, info


def reset(self, *args, **kwargs):
    self._held = 0
    return _reset(self, *args, **kwargs)


_env.AlohaEnv.step, _env.AlohaEnv.reset = step, reset
'''


def install_patch(site: Path) -> None:
    """A .pth file applies the patch in every interpreter, including the evaluation's worker processes."""
    (site / "policybrake_held.py").write_text(PATCH)
    (site / "policybrake_held.pth").write_text("import policybrake_held\n")


def summary(metrics: dict) -> dict:
    held = [bool(s) for s in metrics["successes"]]
    standard = [r >= 4 for r in metrics["max_rewards"]]
    return {
        "n_episodes": len(held),
        "held_successes": held,
        "standard_successes": standard,
        "n_held": sum(held),
        "n_standard": sum(standard),
        "seeds": [e["seed"] for e in metrics["per_episode"]],
        "hold_steps": HOLD_STEPS,
    }


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--batch", type=int, default=10)  # M1 evaluated 10 at a time; 25 changed 1 of 50 episodes
    p.add_argument("--skip-batches", nargs="*", default=[], help="SEED:BATCH already on the laptop")
    p.add_argument("--device", default="cuda")
    p.add_argument("--wait-s", type=float, default=2400)  # one policy upload over a slow link
    a = p.parse_args(argv)
    out = ROOT / "out"
    out.mkdir(parents=True, exist_ok=True)
    status: dict = {"state": "installing", "done": [], "started": time.time()}
    write_json(ROOT / "status.json", status)
    try:
        for cmd in act.install_commands(a.device):
            act.run(cmd, 1800)
        install_patch(next((act.VENV / "lib").glob("python3*/site-packages")))
        for seed in a.seeds:
            policy = ROOT / f"policy{seed}"
            status["state"] = f"waiting for policy {seed}"
            write_json(ROOT / "status.json", status)
            deadline = time.monotonic() + a.wait_s
            while not (policy / "READY").exists():
                if time.monotonic() > deadline:
                    raise SystemExit(f"policy {seed} never arrived")
                time.sleep(5)
            status["state"] = f"evaluating policy {seed}"
            write_json(ROOT / "status.json", status)
            for i, (first, n) in enumerate(batches(a.episodes, a.batch)):
                if f"{seed}:{i}" in a.skip_batches:
                    continue
                eval_dir = ROOT / f"eval{seed}.b{i}"
                shutil.rmtree(eval_dir, ignore_errors=True)
                wall = act.run(act.eval_command(str(policy), str(eval_dir), n, n, a.device, first), 5400)
                metrics = json.loads((eval_dir / "eval_info.json").read_text())["per_task"][0]["metrics"]
                result = {"seed": seed, "eval_wall_s": round(wall, 1), **summary(metrics)}
                write_json(out / f"seed{seed}.b{i}.json", result)
                status["done"].append(f"{seed}:{i}")
                write_json(ROOT / "status.json", status)
        status["state"] = "done"
    except BaseException as e:  # noqa: BLE001 - any failure must reach status.json
        status |= {"state": "failed", "error": str(e)[-500:]}
        raise
    finally:
        write_json(ROOT / "status.json", status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
