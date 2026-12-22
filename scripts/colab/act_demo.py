"""Record demo videos of a trained ACT policy on a Colab VM (a CPU machine is enough).

Expects the policy in /content/demo/policy and act_timing.py next to this file.
Writes /content/demo/demo.tar with the videos and eval_info.json. Standard library only.
Uses simulator seeds 1000 and up, the same nominal seeds as the M1 evaluation: no new test seeds are touched.
"""

import argparse
import subprocess
import sys
import tarfile
from pathlib import Path

import act_timing as act

ROOT = Path("/content/demo")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    for cmd in act.install_commands(a.device):
        subprocess.run(cmd, check=True)
    out = ROOT / "out"
    cmd = act.eval_command(str(ROOT / "policy"), str(out), a.episodes, a.episodes, a.device)
    # act.run sets MUJOCO_GL=egl, which the simulator needs to render; lerobot-eval saves up to 10 mp4s
    act.run(cmd, 3600)
    with tarfile.open(ROOT / "demo.tar", "w") as tar:
        tar.add(out, arcname="demo")
    print("DEMO_DONE", sum(1 for _ in out.rglob("*.mp4")), "videos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
