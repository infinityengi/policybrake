"""Run act_job.py for one seed on Colab from the laptop. Spends compute units; always releases the VM.

The job runs detached on the VM, so a short network loss here does not end it. Every checkpoint is
fetched and verified. If Colab takes the VM away, a new one continues from the last fetched checkpoint.
If this launcher was killed, starting it again attaches to the VM that is still running.
"""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import act_job  # noqa: E402

REPO = Path(__file__).parents[2]
HERE = Path(__file__).parent
SESSIONS = Path.home() / ".config" / "colab-cli" / "sessions.json"
ROOT = "/content/job"
MIN_BALANCE = 90.0
STALE_S = 180.0
# VM time for one seed: training, evaluation, setup and about an hour to spare.
MAX_HOURS = {"act": 4.4, "diffusion": 9.5}
# Extra VM time to download a finished policy. On 26 Dec 2026 a VM was released with the only copy of one.
GRACE_HOURS = 2.0
NO_NEWS_S = 1800.0  # without news for this long, the job may have finished
# A connection can hang unnoticed when the laptop changes networks (seen on 26 Dec 2026), so it is replaced
# regularly, well before the 20 minutes after which Colab took back unconnected VMs.
RECONNECT_S = 600.0
FETCH_SLICE_S = 600.0  # a slow download pauses after this time to look for something newer

START = """
import pathlib, subprocess, sys
root = pathlib.Path("/content/job")
pid = root / "pid"
if not pid.exists():  # this cell may be sent twice
    log = open(root / "log.txt", "a")
    p = subprocess.Popen([sys.executable, "-u", "/content/act_job.py", *{args!r}], stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                         cwd="/content")
    pid.write_text(str(p.pid))
print("STARTED", pid.read_text())
"""

# Colab took back two L4 VMs without a live notebook connection for 20 to 30 minutes (21 Dec 2026).
# The cause is not known, so as a precaution the launcher keeps one connection open to this cell,
# which stays busy for an hour after the job ends, or longer if there is a policy to fetch. It writes the
# state to a file: a busy kernel cannot answer other cells.
HOLD = """
import json, pathlib, time
root = pathlib.Path("/content/job")
def read(p):
    return json.loads(p.read_text()) if p.exists() else None
def snapshot():
    alive = None  # not started yet
    pid = (root / "pid").read_text() if (root / "pid").exists() else ""
    if pid:
        stat = pathlib.Path("/proc", pid, "stat")
        alive = stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    log = root / "log.txt"
    tail = b""
    if log.exists():
        with open(log, "rb") as f:
            f.seek(max(0, log.stat().st_size - 6000))
            tail = f.read()
    packs = [read(m) for m in sorted(root.glob("packs/*/manifest.json"))]
    return dict(time=time.time(), alive=alive, status=read(root / "status.json"), packs=packs,
                tail=tail.decode(errors="replace"))
ended, linger = None, 3600
while root.exists() and (ended is None or time.time() - ended < linger):
    try:
        found = snapshot()
        (root / "probe.tmp").write_text(json.dumps(found))
        (root / "probe.tmp").replace(root / "probe.json")
        if found["alive"] is False and ended is None:
            ended = time.time()
            if (found["status"] or {}).get("state") == "done":
                linger = 12 * 3600  # the VM releases itself before that
    except Exception as e:
        print("HOLD", repr(e))
    print(".", end="", flush=True)
    time.sleep({every})
"""

# The same precaution while a checkpoint is uploaded, which can take over an hour. The job starts after it.
UPLOAD_HOLD = """
import pathlib, time
until = time.time() + 3 * 3600
while time.time() < until and not pathlib.Path("/content/job/uploaded").exists():
    print(".", end="", flush=True)
    time.sleep(10)
"""


class SessionLost(Exception):
    """Colab no longer has the VM."""


class CommandFailed(Exception):
    """A colab command failed for another reason, such as the network."""


def say(*text) -> None:
    print(time.strftime("%H:%M:%S"), *text, flush=True)


def colab(*args: str, stdin: str | None = None, limit_s: float = 600) -> str:
    try:
        p = subprocess.run(["colab", *args], input=stdin, capture_output=True, text=True, timeout=limit_s)
    except subprocess.TimeoutExpired as e:
        raise CommandFailed(f"colab {args[0]} took over {limit_s:.0f} s") from e
    text = p.stdout + p.stderr
    if re.search(r"Session '.*' (not found|appears to be lost)", text):
        raise SessionLost(text.strip()[-300:])
    if p.returncode != 0:
        raise CommandFailed(text.strip()[-600:] or f"colab {args[0]} exited with {p.returncode}")
    return text


def balance() -> float:
    m = re.search(r"Current balance: ([\d.]+)", colab("usage", limit_s=60))
    if not m:
        raise CommandFailed("cannot read the Colab balance")
    return float(m[1])


class Run:
    grace_hours = GRACE_HOURS

    def __init__(self, a: argparse.Namespace, extra: list[str]):
        self.a, self.extra = a, extra
        self.name = f"pb-{a.tag}-s{a.seed}"
        self.dir = REPO / ".local" / a.tag / f"seed{a.seed}"
        self.packs = self.dir / "packs"
        self.packs.mkdir(parents=True, exist_ok=True)
        self.line: subprocess.Popen | None = None
        self.tick = self.seen = time.monotonic()
        self.state_path = self.dir / "launcher.json"
        self.state = {"vm_s": 0.0, "vms": 0, "finished": False}
        if self.state_path.exists():
            self.state |= json.loads(self.state_path.read_text())

    def save(self) -> None:
        act_job.write_json(self.state_path, self.state)

    def spend(self) -> None:
        """Count the VM time since the last call and stop at the limit."""
        now = time.monotonic()
        self.state["vm_s"] += now - self.tick
        self.tick = now
        self.save()
        hours = self.a.max_hours
        if self.state["finished"] or now - self.seen > NO_NEWS_S:
            hours += self.grace_hours
        if self.state["vm_s"] > hours * 3600:
            raise SystemExit(f"stopped: {hours} h VM limit reached; checkpoints are kept")

    def fetched(self) -> list[Path]:
        return sorted(m.parent for m in self.packs.glob("ckpt-*/manifest.json"))

    def session(self) -> dict | None:
        return json.loads(SESSIONS.read_text()).get(self.name) if SESSIONS.exists() else None

    def attachable(self) -> bool:
        """Is there a VM of an earlier launcher to go on with?"""
        return self.session() is not None

    def new_vm(self) -> None:
        gpu = [] if self.a.device == "cpu" else ["--gpu", "L4"]
        for n in range(1, self.a.tries + 1):
            try:
                colab("new", "-s", self.name, *gpu)
                break
            except CommandFailed as e:
                # Nothing is assigned when this fails, so waiting costs nothing. Network failures count too.
                if n == self.a.tries:
                    raise
                busy = re.search("HTTP 503|Allocation refused", str(e))
                say(f"try {n}/{self.a.tries}:", "no machine free" if busy else str(e)[-160:])
                time.sleep(self.a.retry_s)
        # The endpoint lets us release the VM even if the CLI forgets the session name.
        self.state["endpoint"] = (self.session() or {}).get("endpoint")
        old = self.packs / "final"
        if old.exists():  # scores of a policy that was lost with its VM: the next one is a different policy
            old.rename(self.dir / f"lost-final-{self.state['vms']}")
        self.state["vms"] += 1
        self.state["finished"] = False
        self.tick = self.seen = time.monotonic()  # waiting for a machine is free
        self.save()
        say(f"VM {self.state['vms']} ready")

    def connect(self, cell: str = HOLD) -> bool:
        """Keep one live notebook connection open. Return True if a new one had to be started."""
        if self.line and self.line.poll() is None:
            if time.monotonic() - self.line_since < RECONNECT_S:
                return False
            self.line.kill()
            self.line.wait()
        say("opening the notebook connection")
        with open(self.dir / "connection.log", "a") as log:
            cmd = ["colab", "exec", "-s", self.name, "--timeout", "0"]
            self.line = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log, text=True)
        self.line_since = time.monotonic()
        self.line.stdin.write(cell.replace("{every}", "10"))
        self.line.stdin.close()
        return True

    def upload(self, local: Path, remote: str) -> None:
        for n in range(1, 6):
            try:
                colab("upload", "-s", self.name, str(local), remote)
                return
            except CommandFailed as e:
                if n == 5:
                    raise
                say(f"upload try {n} of {local.name} failed:", str(e)[-120:])
                time.sleep(min(10, self.a.poll_s))

    def vm_exec(self, code: str) -> None:
        """Run a short cell that is safe to repeat. `colab exec` can hang far beyond its own timeout."""
        for n in range(1, 4):
            try:
                colab("exec", "-s", self.name, "--timeout", "60", stdin=code, limit_s=90)
                return
            except CommandFailed as e:
                if n == 3:
                    raise
                say(f"command try {n} failed:", str(e)[-120:])
                time.sleep(min(10, self.a.poll_s))

    def release(self) -> None:
        if self.line:
            self.line.kill()
            self.line.wait()
            self.line = None
        for target in (self.name, self.state.get("endpoint")):
            if target:
                try:
                    colab("stop", "-s", target, limit_s=120)
                except (SessionLost, CommandFailed):
                    pass

    def start_job(self) -> None:
        make = f"import pathlib; pathlib.Path('{ROOT}/resume').mkdir(parents=True, exist_ok=True)"
        self.vm_exec(make)
        for f in ("act_timing.py", "act_job.py"):
            self.upload(HERE / f, f"/content/{f}")
        args = ["--seed", str(self.a.seed), "--device", self.a.device, *self.extra]
        args += ["--policy", self.a.policy]
        packs = self.fetched()
        if packs:
            step = int(packs[-1].name.split("-")[1])
            say(f"uploading the checkpoint of step {step}")
            # The CLI allows about 30 s per file. Older checkpoints have parts of 48 MB.
            small = self.dir / "upload"
            act_job.resplit(packs[-1], small, act_job.PART_BYTES)
            for f in sorted(small.iterdir()):
                self.connect(UPLOAD_HOLD)
                self.upload(f, f"{ROOT}/resume/{f.name}")
                self.spend()
            self.upload(small / "manifest.json", f"{ROOT}/uploaded")
            shutil.rmtree(small)
            try:
                self.line.wait(timeout=60)
            except subprocess.TimeoutExpired as e:
                raise CommandFailed("the notebook is still busy after the upload") from e
            args += ["--resume-step", str(step)]
        # In case the laptop dies. The launcher's last limit comes ten minutes earlier.
        self.spend()
        left = int((self.a.max_hours + self.grace_hours) * 3600 - self.state["vm_s"]) + 600
        args += ["--release-after-s", str(left)]
        self.vm_exec(START.format(args=args))
        say("job started:", *args)

    def fetch(self, manifest: dict) -> bool:
        """Download a pack. Return False after a time slice; the next call goes on from there."""
        dest = self.packs / manifest["name"]
        if (dest / "manifest.json").exists():
            return True
        dest.mkdir(exist_ok=True)
        start = time.monotonic()
        for n, p in enumerate(manifest["parts"], 1):
            local = dest / p["file"]
            if not (local.exists() and hashlib.sha256(local.read_bytes()).hexdigest() == p["sha256"]):
                remote = f"{ROOT}/packs/{manifest['name']}/{p['file']}"
                colab("download", "-s", self.name, remote, str(local))
                if hashlib.sha256(local.read_bytes()).hexdigest() != p["sha256"]:
                    raise CommandFailed(f"checksum mismatch: {local}")
                self.spend()  # a 3 GB checkpoint takes most of an hour
                if n < len(manifest["parts"]) and time.monotonic() - start >= FETCH_SLICE_S:
                    say(f"{manifest['name']}: {n} of {len(manifest['parts'])} parts")
                    return False
        act_job.write_json(dest / "manifest.json", manifest)
        mb = sum(p["bytes"] for p in manifest["parts"]) / 1e6
        say(f"fetched {manifest['name']}: {mb:.0f} MB in {time.monotonic() - start:.0f} s")
        if manifest["name"].startswith("ckpt-"):
            for old in self.packs.glob("ckpt-*"):  # also those cut off by a lost VM
                if old != dest:
                    shutil.rmtree(old)
        return True

    def read_probe(self) -> dict | None:
        """Fetch the state file. None when the watching cell has not written it lately."""
        local = self.dir / "probe.json"
        local.unlink(missing_ok=True)
        try:
            colab("download", "-s", self.name, f"{ROOT}/probe.json", str(local), limit_s=90)
        except CommandFailed as e:
            if "not found" in str(e):
                return None
            raise
        r = json.loads(local.read_text())
        return r if time.time() - r["time"] < STALE_S else None

    def probe(self) -> dict:
        fresh = self.connect()
        for _ in range(6 if fresh else 1):
            r = self.read_probe()
            if r is not None:
                return r
            time.sleep(min(5, self.a.poll_s))
        # Ask Colab for its own list: a failed request does not prove that the VM is gone.
        if f"[{self.name}]" not in colab("sessions", limit_s=90):
            raise SessionLost("not in Colab's list of sessions")
        raise CommandFailed("no recent state file")

    def follow(self) -> dict:
        """Poll until the job ends. Return its final status."""
        while True:
            self.spend()
            try:
                r = self.probe()
                self.seen = time.monotonic()
                (self.dir / "tail.txt").write_text(r["tail"])
                steps = re.findall(r"(\d+)/\d+ \[[^\]]*\]INFO[^\n]*?loss:(\S+)", r["tail"])
                status = r["status"] or {}
                at = f"step {steps[-1][0]} loss {steps[-1][1]}" if steps else ""
                say(f"{self.state['vm_s'] / 3600:.2f} h", status.get("stage", "starting"), at)
                if status.get("state") == "done":
                    self.state["finished"] = True
                    act_job.write_json(self.dir / "status.json", status)
                    # The scores are small, the policy has 1 GB.
                    if not self.fetch(next(m for m in r["packs"] if m["name"] == "final")):
                        continue
                # Newest first: an older checkpoint is useless once a newer one is here.
                have = {p.name for p in self.fetched()}
                ckpts = [m for m in r["packs"] if m["name"].startswith("ckpt-")]
                if ckpts and ckpts[-1]["name"] > max(have, default=""):
                    if not self.fetch(ckpts[-1]):
                        continue
                if status.get("state") == "done":
                    return status
                if status.get("state") == "failed" or r["alive"] is False:
                    colab("download", "-s", self.name, f"{ROOT}/log.txt", str(self.dir / "log.txt"))
                    return {"state": "failed", "error": "process died", **status}
                if balance() <= MIN_BALANCE:
                    raise SystemExit(f"stopped: balance at or below {MIN_BALANCE}; checkpoints are kept")
            except CommandFailed as e:
                say("will try again:", str(e)[-200:])
            time.sleep(self.a.poll_s)

    def finish(self, status: dict) -> dict:
        """Extract the final policy and evaluation, then drop the large packs."""
        shutil.rmtree(self.dir / "final", ignore_errors=True)
        act_job.unpack(self.packs / "final", self.dir)
        ckpt = self.dir / "ckpt"
        act_job.unpack(self.fetched()[-1], ckpt)
        [step_dir] = list(ckpt.iterdir())
        shutil.rmtree(self.dir / "policy", ignore_errors=True)
        (step_dir / "pretrained_model").rename(self.dir / "policy")
        shutil.rmtree(ckpt)
        shutil.rmtree(self.packs)
        info = json.loads((self.dir / "final" / "eval" / "eval_info.json").read_text())
        result = {k: v for k, v in status.items() if k not in ("state", "stage")}
        result["overall"] = {k: v for k, v in info["overall"].items() if not k.startswith("video")}
        result["successes"] = info["per_task"][0]["metrics"]["successes"]
        result |= {"vm_hours": round(self.state["vm_s"] / 3600, 2), "vms": self.state["vms"]}
        self.state_path.unlink()
        return result


def parse(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(epilog="other options are passed to act_job.py")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--policy", choices=list(MAX_HOURS), default="act")
    p.add_argument("--tag", help="names the session and the output folder; default: the policy")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--max-hours", type=float, help="VM time for this seed, all VMs together")
    p.add_argument("--max-vms", type=int, default=8)
    p.add_argument("--tries", type=int, default=120)
    p.add_argument("--retry-s", type=float, default=300)
    p.add_argument("--poll-s", type=float, default=120)
    a, extra = p.parse_known_args(argv)
    a.tag = a.tag or a.policy
    a.max_hours = a.max_hours or MAX_HOURS[a.policy]
    return a, extra


def drive(run: Run, out: Path, protect: bool) -> dict:
    """Run the job to its end on as many VMs as it takes. Return its final status."""
    a = run.a
    before = balance()
    if before <= MIN_BALANCE:
        raise SystemExit(f"balance {before} is at or below {MIN_BALANCE}")
    if protect and out.exists():
        raise SystemExit(f"{out} already exists; rename it to keep it")
    lock = open(run.dir / "lock", "w")  # held until this process ends
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{run.name} is already running in another launcher") from None
    run.lock = lock
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
    say(f"{run.name}: balance {before}, output {run.dir}")
    try:
        attach = run.attachable()
        while True:
            try:
                if not attach:
                    run.new_vm()
                    try:
                        run.start_job()
                    except CommandFailed as e:
                        raise SessionLost(f"could not start the job: {e}") from e
                return run.follow()
            except SessionLost as e:
                say("VM lost:", str(e)[-200:])
                run.release()
                if run.state["vms"] >= a.max_vms:
                    raise SystemExit(f"gave up after {a.max_vms} VMs; checkpoints are kept") from e
                attach = False
    finally:
        run.release()


def main(argv: list[str] | None = None) -> int:
    a, extra = parse(argv)
    run = Run(a, extra)
    out = REPO / "results" / f"{a.tag}-seed{a.seed}.json" if a.tag == a.policy else run.dir / "result.json"
    status = drive(run, out, protect=a.tag == a.policy)
    if status["state"] != "done":
        say("FAILED", status.get("error"), "- see", run.dir / "log.txt")
        return 1
    result = run.finish(status)
    out.write_text(json.dumps(result, indent=2) + "\n")
    say(f"done, balance {balance()}, result {out}")
    print(json.dumps(result["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
