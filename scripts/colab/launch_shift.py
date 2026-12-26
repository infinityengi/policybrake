"""Run the M2 pilot (shift_job.py) on Colab from the laptop. Spends compute units; always releases the VM.

    launch_shift.py              both policies, nominal and the four severe conditions, 10 episodes each
    launch_shift.py --rehearse   ACT only, 2 conditions of 2 episodes on a CPU machine, seeds from 1000

Finished evaluations are fetched one by one. Running the script again does only the missing ones. The
connection, download and release code is the one of launch_act.py.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import act_job  # noqa: E402
import launch_act  # noqa: E402
import shift_job  # noqa: E402
from launch_act import HERE, REPO, ROOT, CommandFailed, colab, say  # noqa: E402

FILES = ("act_timing.py", "act_job.py", "held_parts.py", "held_eval.py", "shift_sim.py", "shift_job.py")
REHEARSE = ["--policies", "act", "--conditions", "nominal", "delay-severe"]
REHEARSE += ["--first-seed", "1000", "--episodes", "2", "--device", "cpu"]


def policy_dir(name: str) -> Path:
    return REPO / ".local" / name / "seed0" / "policy"


def verdict(runs: list[dict]) -> dict:
    """The two pilot rules of docs/SPEC.md."""
    shifted = dict.fromkeys(r["condition"] for r in runs if r["condition"] != "nominal")
    done = {r["condition"] for r in runs if r["n_standard"]}
    return {
        "too_hard": [c for c in shifted if c not in done],  # these become the midpoint of mild and severe
        "any_violation": any(r["n_violation"] for r in runs),  # if not, revise the definitions
    }


class ShiftRun(launch_act.Run):
    grace_hours = 0.25  # an evaluation is fetched in seconds, unlike a 1 GB policy

    def __init__(self, a: argparse.Namespace, job_args: list[str]):
        super().__init__(a, job_args)
        self.job = shift_job.parse(job_args)

    def done(self) -> list[str]:
        return [m.parent.name.removeprefix("unit-") for m in self.packs.glob("unit-*/manifest.json")]

    def attachable(self) -> bool:
        if self.session() is None:
            return False
        if self.state.get("sent"):
            return True
        self.release()  # its launcher died before the policies were there
        return False

    def start_job(self) -> None:
        self.state["sent"] = False
        self.save()
        missing = [u for u in shift_job.units(self.job) if u[0] not in self.done()]
        policies = list(dict.fromkeys(p for _, p, _ in missing))
        folders = [f"{ROOT}/policies/{p}" for p in policies]
        self.vm_exec(f"import os; [os.makedirs(d, exist_ok=True) for d in {folders!r}]")
        for f in FILES:
            self.upload(HERE / f, f"/content/{f}")
        self.spend()
        left = int((self.a.max_hours + self.grace_hours) * 3600 - self.state["vm_s"]) + 600
        args = [*self.extra, "--release-after-s", str(left)]
        if self.done():
            args += ["--skip", *self.done()]
        self.vm_exec(launch_act.START.replace("act_job.py", "shift_job.py").format(args=args))
        say("job started:", *args)
        # The job installs and evaluates the first policy while the second one is still on its way.
        for p in policies:
            say(f"uploading policy {p}")
            packed = self.dir / "upload"
            act_job.pack(policy_dir(p), packed, p)
            for f in sorted((packed / p).glob("part-*")):
                self.connect()
                self.upload(f, f"{ROOT}/policies/{p}/{f.name}")
                self.spend()
            self.upload(packed / p / "manifest.json", f"{ROOT}/policies/{p}/manifest.json")
            shutil.rmtree(packed)
        self.state["sent"] = True
        self.save()

    def follow(self) -> dict:
        while True:
            self.spend()
            try:
                r = self.probe()
                self.seen = time.monotonic()
                (self.dir / "tail.txt").write_text(r["tail"])
                status = r["status"] or {}
                say(f"{self.state['vm_s'] / 3600:.2f} h", status.get("stage", "starting"))
                for manifest in r["packs"]:
                    self.fetch(manifest)
                if status.get("state") == "done":
                    act_job.write_json(self.dir / "status.json", status)
                    return status
                if status.get("state") == "failed" or r["alive"] is False:
                    colab("download", "-s", self.name, f"{ROOT}/log.txt", str(self.dir / "log.txt"))
                    return {"state": "failed", "error": "process died", **status}
                if launch_act.balance() <= launch_act.MIN_BALANCE:
                    raise SystemExit(f"stopped: balance at or below {launch_act.MIN_BALANCE}")
            except CommandFailed as e:
                say("will try again:", str(e)[-200:])
            time.sleep(self.a.poll_s)

    def finish(self, status: dict) -> dict:
        runs = []
        for name, *_ in shift_job.units(self.job):
            act_job.unpack(self.packs / f"unit-{name}", self.dir / "runs")
            runs.append(json.loads((self.dir / "runs" / name / "result.json").read_text()))
        result = {k: v for k, v in status.items() if k not in ("state", "stage")}
        result |= {"vm_hours": round(self.state["vm_s"] / 3600, 2), "vms": self.state["vms"]}
        result["policy_sha256"] = {
            p: hashlib.sha256((policy_dir(p) / "model.safetensors").read_bytes()).hexdigest()
            for p in self.job.policies
        }
        return result | {"verdict": verdict(runs), "runs": runs}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--max-hours", type=float, help="VM time, all VMs together")
    p.add_argument("--max-vms", type=int, default=4)
    p.add_argument("--tries", type=int, default=120)
    p.add_argument("--retry-s", type=float, default=300)
    p.add_argument("--poll-s", type=float, default=60)
    a = p.parse_args(argv)
    a.seed, a.tag = 0, "rehearse-pilot" if a.rehearse else "pilot"  # the training seed of both policies
    a.device = "cpu" if a.rehearse else "cuda"
    a.max_hours = a.max_hours or (0.7 if a.rehearse else 1.6)
    if a.rehearse:  # always from the start, unlike the pilot
        shutil.rmtree(REPO / ".local" / a.tag / "seed0", ignore_errors=True)
    run = ShiftRun(a, REHEARSE if a.rehearse else [])
    out = run.dir / "result.json" if a.rehearse else REPO / "results" / "m2-pilot.json"
    status = launch_act.drive(run, out, protect=not a.rehearse)
    if status["state"] != "done":
        say("FAILED", status.get("error"), "- see", run.dir / "log.txt")
        return 1
    result = run.finish(status)
    out.write_text(json.dumps(result, indent=1) + "\n")
    say(f"done, balance {launch_act.balance()}, result {out}")
    for r in result["runs"]:
        counts = (f"{k} {r['n_' + k]}" for k in ("standard", "held", "violation", "dropped"))
        print(f"{r['name']:26}", *counts, f"of {len(r['seeds'])}")
    print(json.dumps(result["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
