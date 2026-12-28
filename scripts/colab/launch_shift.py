"""Run the M2 and M3 evaluations (shift_job.py) on Colab from the laptop. Always releases the VM.

    launch_shift.py              both policies, nominal and the four severe conditions, 10 episodes each
    launch_shift.py --protected  both policies, all nine conditions, 50 episodes each on the test seeds
    launch_shift.py --protected --margin 0.9
                                 V2 of M3: the arm filter, nominal and camera-severe, on the same seeds
    launch_shift.py --tune --margin 0.9
                                 the arm filter's tuning run: both policies, 3 conditions, 20 episodes each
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

FILES = ("act_timing.py", "act_job.py", "held_parts.py", "held_eval.py")
FILES += ("arm_filter.py", "shift_sim.py", "shift_job.py")
REHEARSE = ["--policies", "act", "--conditions", "nominal", "delay-severe"]
REHEARSE += ["--first-seed", "1000", "--episodes", "2", "--batch", "1", "--device", "cpu"]
PILOT_RESULT = REPO / "results" / "m2-pilot.json"
MAX_HOURS = {"rehearse": 0.7, "pilot": 1.6, "protected": 9.5, "tune": 1.6, "protected-filter": 2.3}
MAX_OVERSPEED = 6  # of the 120 tuning episodes, docs/M3-FILTER.md


def policy_dir(name: str) -> Path:
    return REPO / ".local" / name / "seed0" / "policy"


def policy_sha256(name: str) -> str:
    return hashlib.sha256((policy_dir(name) / "model.safetensors").read_bytes()).hexdigest()


def check_policies(names: list[str]) -> None:
    """The protected and tuning runs must use the policies of the pilot."""
    if not PILOT_RESULT.exists():
        raise SystemExit(f"no pilot result: {PILOT_RESULT}")
    known = json.loads(PILOT_RESULT.read_text())["policy_sha256"]
    for name in names:
        if policy_sha256(name) != known[name]:
            raise SystemExit(f"{policy_dir(name)} is not the policy of the pilot")


def verdict(runs: list[dict]) -> dict:
    """The two pilot rules of docs/SPEC.md."""
    shifted = dict.fromkeys(r["condition"] for r in runs if r["condition"] != "nominal")
    done = {r["condition"] for r in runs if r["n_standard"]}
    return {
        "too_hard": [c for c in shifted if c not in done],  # these become the midpoint of mild and severe
        "any_violation": any(r["n_violation"] for r in runs),  # if not, revise the definitions
    }


def tuning_verdict(runs: list[dict]) -> dict:
    """The rule of docs/M3-FILTER.md for keeping the margin. Success rates do not decide."""
    n = sum(r["n_overspeed"] for r in runs)
    return {
        "overspeed_episodes": n,
        "of": sum(len(r["seeds"]) for r in runs),
        "keep": n <= MAX_OVERSPEED,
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
        policies = list(dict.fromkeys(u[1] for u in missing))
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
        batches: dict[tuple[str, str], list[dict]] = {}
        for name, policy, condition, *_ in shift_job.units(self.job):
            act_job.unpack(self.packs / f"unit-{name}", self.dir / "runs")
            batch = json.loads((self.dir / "runs" / name / "result.json").read_text())
            batches.setdefault((policy, condition), []).append(batch)
        runs = [shift_job.join(b) for b in batches.values()]
        result = {k: v for k, v in status.items() if k not in ("state", "stage")}
        result |= {"vm_hours": round(self.state["vm_s"] / 3600, 2), "vms": self.state["vms"]}
        result["policy_sha256"] = {p: policy_sha256(p) for p in self.job.policies}
        settings = shift_job.filter_settings(self.job)
        if settings:
            result["filter"] = settings
        if self.job.tune and not settings["model_error"]:
            result["verdict"] = tuning_verdict(runs)
        elif not self.job.tune and not self.job.protected:
            result["verdict"] = verdict(runs)
        return result | {"runs": runs}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--protected", action="store_true")
    mode.add_argument("--tune", action="store_true")
    p.add_argument("--margin", type=float, choices=[0.9, 0.8], help="use the arm filter (V2)")
    p.add_argument(
        "--model-error", type=float, choices=[0.2], help="for --tune: a 20%% too sluggish arm model"
    )
    p.add_argument("--max-hours", type=float, help="VM time, all VMs together")
    p.add_argument("--max-vms", type=int, help="default 4, or 8 for the protected runs")
    p.add_argument("--tries", type=int, default=120)
    p.add_argument("--retry-s", type=float, default=300)
    p.add_argument("--poll-s", type=float, default=60)
    a = p.parse_args(argv)
    if a.tune and a.margin is None:
        p.error("--tune needs --margin")
    if a.margin and not (a.tune or a.rehearse or a.protected):
        p.error("--margin needs --tune, --rehearse or --protected")
    if a.protected and a.margin not in (None, shift_job.FIXED_MARGIN):
        p.error(f"the margin of the protected runs is {shift_job.FIXED_MARGIN}")
    if a.model_error and not a.tune:
        p.error("--model-error needs --tune")
    a.seed = 0  # the training seed of both policies
    kind = "rehearse" if a.rehearse else "protected" if a.protected else "tune" if a.tune else "pilot"
    a.tag = kind
    if a.rehearse:
        a.tag += "-filter" if a.margin else "-pilot"
    elif a.margin:  # each setting has its own folder, so that a resumed run never mixes them
        a.tag += f"-m{100 * a.margin:.0f}" + (f"-e{100 * a.model_error:.0f}" if a.model_error else "")
    a.device = "cpu" if a.rehearse else "cuda"
    a.max_hours = a.max_hours or MAX_HOURS["protected-filter" if a.protected and a.margin else kind]
    a.max_vms = a.max_vms or (8 if a.protected else 4)
    if a.rehearse:  # always from the start, unlike the others
        shutil.rmtree(REPO / ".local" / a.tag / "seed0", ignore_errors=True)
    job_args = REHEARSE if a.rehearse else [] if kind == "pilot" else [f"--{kind}"]
    if a.margin:
        job_args = [*job_args, "--margin", str(a.margin)]
    if a.model_error:
        job_args = [*job_args, "--model-error", str(a.model_error)]
    run = ShiftRun(a, job_args)
    if a.protected or a.tune:
        check_policies(run.job.policies)
    out = (
        run.dir / "result.json"
        if a.rehearse
        else REPO / "results" / f"{'m3' if a.margin else 'm2'}-{a.tag}.json"
    )
    status = launch_act.drive(run, out, protect=not a.rehearse)
    if status["state"] != "done":
        say("FAILED", status.get("error"), "- see", run.dir / "log.txt")
        return 1
    result = run.finish(status)
    out.write_text(json.dumps(result, indent=1) + "\n")
    say(f"done, balance {launch_act.balance()}, result {out}")
    for r in result["runs"]:
        counts = (
            f"{k} {r['n_' + k]}"
            for k in ("standard", "held", "violation", "overspeed", "dropped")
            if f"n_{k}" in r
        )
        print(f"{r['name']:26}", *counts, f"of {len(r['seeds'])}")
    if "verdict" in result:
        print(json.dumps(result["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
