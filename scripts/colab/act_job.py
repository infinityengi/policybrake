"""Train ACT or the diffusion policy for one seed and evaluate it.

Runs detached on the Colab VM, started by launch_act.py.
Each checkpoint is packed into numbered parts with checksums, so the laptop can fetch it during the run
and a new VM can continue from it. The state is in `status.json`. Standard library only.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import act_timing as act

PART_BYTES = 8 * 1024 * 1024  # on a bad line, 48 MB parts timed out again and again and saved nothing
# 100,000 steps took about 3.3 h for ACT and need about 7.9 h for the diffusion policy (0.286 s per step).
TRAIN_LIMIT_S = {"act": 4.5 * 3600, "diffusion": 9 * 3600}


def write_json(path: Path, data: dict) -> None:
    """Replace the file in one step, so a reader never sees half of it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def split(chunks: Iterator[bytes], out: Path, name: str) -> dict:
    """Write numbered parts to `out`. The manifest is written last: it marks a complete pack."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    parts = []
    for data in chunks:
        part = out / f"part-{len(parts):03d}"
        part.write_bytes(data)
        parts.append({"file": part.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"name": name, "parts": parts}
    write_json(out / "manifest.json", manifest)
    return manifest


def resplit(pack_dir: Path, out: Path, part_bytes: int) -> dict:
    """Copy a verified pack with smaller parts."""
    manifest = json.loads((pack_dir / "manifest.json").read_text())

    def chunks() -> Iterator[bytes]:
        for p in manifest["parts"]:
            data = (pack_dir / p["file"]).read_bytes()
            for i in range(0, len(data), part_bytes):
                yield data[i : i + part_bytes]

    return split(chunks(), out, manifest["name"])


def pack(src: Path, dest: Path, name: str, part_bytes: int = PART_BYTES, skip: str = "") -> dict:
    """Tar `src` into parts under `dest/name`, without the entry called `skip`."""
    tar_path = dest / f"{name}.tar"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as t:
        for item in sorted(src.iterdir()):
            if item.name != skip:
                t.add(item, arcname=f"{src.name}/{item.name}")
    with open(tar_path, "rb") as f:
        manifest = split(iter(lambda: f.read(part_bytes), b""), dest / name, name)
    tar_path.unlink()
    return manifest


def unpack(pack_dir: Path, dest: Path) -> None:
    """Check every part against the manifest, join them and extract into `dest`."""
    manifest = json.loads((pack_dir / "manifest.json").read_text())
    joined = pack_dir / "joined.tar"
    try:
        with open(joined, "wb") as f:
            for p in manifest["parts"]:
                data = (pack_dir / p["file"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != p["sha256"]:
                    raise SystemExit(f"checksum mismatch: {pack_dir / p['file']}")
                f.write(data)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(joined) as t:
            t.extractall(dest, filter="data")
    finally:
        joined.unlink(missing_ok=True)


class Packer:
    """Pack each new checkpoint. LeRobot moves the `last` link only after a checkpoint is complete.

    The one of `final_step` is packed without the optimizer state, two thirds of its size: only
    evaluation follows it.
    """

    def __init__(self, checkpoints: Path, packs: Path, done_step: int = 0, final_step: int = 0):
        self.checkpoints, self.packs, self.done_step = checkpoints, packs, done_step
        self.final_step = final_step

    def poll(self) -> None:
        last = self.checkpoints / "last"
        if not last.exists():
            return
        step_dir = last.resolve()
        step = int(step_dir.name)
        if step <= self.done_step:
            return
        skip = "training_state" if step == self.final_step else ""
        pack(step_dir, self.packs, f"ckpt-{step:07d}", skip=skip)
        self.done_step = step
        # Keep the previous pack: the laptop may still be fetching it.
        for old in sorted(self.packs.glob("ckpt-*"))[:-2]:
            shutil.rmtree(old, ignore_errors=True)


def train_command(out: Path, a: argparse.Namespace) -> list[str]:
    cmd = act.train_command(str(out), a.steps, a.log_freq, a.batch, a.workers, a.device, a.policy)
    drop = ("--seed=", "--save_freq=", "--job_name=")
    kept = [c for c in cmd if not c.startswith(drop)]
    name = f"--job_name={a.policy}_seed{a.seed}"
    return [*kept, f"--seed={a.seed}", f"--save_freq={a.save_freq}", name, *a.train_arg]


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/content/job"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--policy", choices=list(TRAIN_LIMIT_S), default="act")
    p.add_argument(
        "--train-arg", action="append", default=[], help="passed to lerobot-train; rehearsals only"
    )
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--save-freq", type=int, default=20_000)
    p.add_argument("--log-freq", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-batch", type=int, default=10)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--train-limit-s", type=float, help="default: depends on the policy")
    p.add_argument("--release-after-s", type=int, default=0, help="the VM gives itself back after this time")
    p.add_argument(
        "--resume-step", type=int, default=0, help="continue from the pack uploaded to root/resume"
    )
    a = p.parse_args(argv)
    a.train_limit_s = a.train_limit_s or TRAIN_LIMIT_S[a.policy]
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    if a.release_after_s:
        act.release_vm_after(a.release_after_s)
    install = act.install_commands(a.device, a.policy)
    out, packs = a.root / "train", a.root / "packs"
    packs.mkdir(parents=True, exist_ok=True)
    status: dict = {"state": "running", "stage": "install", "seed": a.seed, "steps": a.steps}
    status |= {"host": act.host_block(), "lerobot": install[-1][-1], "resumed_from": a.resume_step}
    status |= {"policy": a.policy} | ({"train_arg": a.train_arg} if a.train_arg else {})
    status |= {"dataset": f"{act.DATASET}@{act.DATASET_REVISION}", "batch": a.batch}
    status_path = a.root / "status.json"

    def stage(name: str) -> None:
        status["stage"] = name
        write_json(status_path, status)

    packer = Packer(out / "checkpoints", packs, a.resume_step, a.steps)
    finished = threading.Event()

    def watch() -> None:
        while not finished.wait(5):
            try:
                packer.poll()
            except Exception as e:  # retried at the next poll; the final poll below is not guarded
                print("PACK ERROR", repr(e), flush=True)

    watcher = threading.Thread(target=watch, daemon=True)
    try:
        stage("install")
        status["install_s"] = round(sum(act.run(c, 900) for c in install), 1)
        final = a.root / "final"
        final.mkdir(exist_ok=True)
        frozen = subprocess.run(act.freeze_command(), capture_output=True, text=True, check=True).stdout
        (final / "packages.txt").write_text(frozen)

        cmd = train_command(out, a)
        if a.resume_step:
            unpack(a.root / "resume", out / "checkpoints")
            [step_dir] = [d for d in (out / "checkpoints").iterdir() if d.name.isdigit()]
            (out / "checkpoints" / "last").symlink_to(step_dir.name)
            cmd = act.resume_command(str(step_dir))
        watcher.start()
        stage("train")
        if a.resume_step < a.steps:
            stamps: list[float] = []
            status["train_wall_s"] = round(act.run(cmd, a.train_limit_s, stamps), 1)
            if len(stamps) > 3:
                status["s_per_step"] = round(act.seconds_per_step(stamps, a.log_freq), 4)

        stage("eval")
        policy = out / "checkpoints" / "last" / "pretrained_model"
        eval_cmd = act.eval_command(str(policy), str(final / "eval"), a.episodes, a.eval_batch, a.device)
        status["eval_wall_s"] = round(act.run(eval_cmd, 5400), 1)
        status |= {"eval_episodes": a.episodes, "eval_batch": a.eval_batch, "eval_first_seed": 1000}

        stage("pack")
        finished.set()
        watcher.join()
        packer.poll()
        pack(final, packs, "final")
        status["state"] = "done"
    except BaseException as e:
        finished.set()
        status |= {"state": "failed", "error": f"{type(e).__name__}: {e}"}
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(status_path, status)
    print("JOB", status["state"], status.get("error", ""), flush=True)
    return 0 if status["state"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
