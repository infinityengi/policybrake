# /// script
# requires-python = "==3.12.*"
# dependencies = ["gym-aloha==0.1.5", "mujoco==3.8.1", "numpy", "pyarrow"]
# ///
"""Test the arm filter on the human demonstrations, with artificial jumps between them. See docs/M3-FILTER.md.

No policy and no evaluation seed is involved. To imitate the switch to a new action chunk, pieces of different
demonstrations are joined every 100 steps (as ACT) or 32 steps (as diffusion).
Usage: just filter-check DATASET_DIR (the dataset's parquet files, as for demo_replay.py).
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "scripts" / "colab")]
KINDS = {"smooth": None, "jump100": 100, "jump32": 32}  # control steps between jumps
STEPS = 400
GAIN = [85.5, 99.2, 46.1, 29.5, 25.2, 58.1]  # 1/s: peak speed per rad of command jump, measured 27 Dec 2026
FILTERS = {
    "none": None,
    "rate limit": "rate",
    "one gain per joint": "gain",
    "prediction 90%": {"margin": 0.9},
    "prediction 80%": {"margin": 0.8},
    "prediction 90%, model 20% too sluggish": {"margin": 0.9, "model_error": 0.2},
    "prediction 90%, model 20% too lively": {"margin": 0.9, "model_error": -0.2},
}
CHOSEN = "prediction 90%"


def sequence(demos: list, i: int, period: int | None):
    """Demonstration i, or pieces of demonstrations i, i + 7, i + 14, ... with a jump every `period` steps."""
    if period is None:
        return demos[i]
    return [demos[(i + 7 * (t // period)) % len(demos)][t] for t in range(STEPS)]


def ready(rows: dict) -> list[str]:
    """Why the filter is not ready for the tuning run. The limits are those of docs/M3-FILTER.md."""
    reasons = [
        f"{kind}: {rows[kind]['over']} sequences over a limit, at most {most}"
        for kind, most in (("smooth", 0), ("jump100", 1), ("jump32", 15))
        if rows[kind]["over"] > most
    ]
    changed = rows["smooth"]["changed_percent"]
    if changed > 2:
        reasons.append(f"{changed}% of the steps of the demonstrations changed, at most 2%")
    return reasons


def run(job: tuple) -> dict:
    """Drive the arms through one sequence."""
    import demo_replay as replay
    import mujoco
    import numpy as np
    from arm_filter import ARM_ACTIONS, ArmFilter
    from shift_sim import SPEED_LIMIT

    actions, name = job
    m, arms = replay.scene(), ARM_ACTIONS.ravel()
    limit, gain = np.array([*SPEED_LIMIT.values()] * 2), np.array(GAIN * 2)
    d = mujoco.MjData(m)
    d.qpos[:] = [*replay.START, 0.2, 0.5, 0.05, 1, 0, 0, 0]
    d.ctrl[:] = replay.START
    mujoco.mj_forward(m, d)
    kind = FILTERS[name]
    f = ArmFilter(m, SPEED_LIMIT, **kind) if isinstance(kind, dict) else None
    prev = np.array(replay.START_ACTION, dtype=float)
    if f:
        f.reset(prev)
    joints = np.r_[0:6, 8:14]
    peak, changed, ms = np.zeros(12), 0, []
    for want in np.asarray(actions, dtype=float):
        t = time.perf_counter()
        sent = want.copy()
        if f:
            sent = f(want, d)
        elif kind:
            base = prev[arms] if kind == "rate" else d.qpos[joints]
            step = limit * 0.02 if kind == "rate" else limit / gain
            sent[arms] = base + np.clip(want[arms] - base, -step, step)
        ms.append(1000 * (time.perf_counter() - t))
        changed += bool(np.abs(sent - want).max() > 1e-6)
        prev = sent
        d.ctrl[:] = replay.control(sent)
        for _ in range(replay.SUBSTEPS):
            mujoco.mj_step(m, d)
            peak = np.maximum(peak, np.abs(d.qvel[joints]))
    return {"worst": float((peak / limit).max()), "changed": changed, "steps": len(actions), "ms": ms}


def main() -> int:
    import demo_replay as replay
    import numpy as np

    demos = replay.demonstrations(Path(sys.argv[1]))
    keys = [(name, kind) for name in FILTERS for kind in KINDS]
    jobs = [
        (np.array(sequence(demos, i, KINDS[kind])), name) for name, kind in keys for i in range(len(demos))
    ]
    with Pool(3) as pool:
        done = pool.map(run, jobs, chunksize=10)
    table: dict = {name: {} for name in FILTERS}
    for n, (name, kind) in enumerate(keys):
        part = done[n * len(demos) : (n + 1) * len(demos)]
        ms = [x for r in part for x in r["ms"]]
        table[name][kind] = row = {
            "over": sum(r["worst"] > 1 for r in part),
            "of": len(part),
            "worst_speed_over_limit": round(max(r["worst"] for r in part), 2),
            "changed_percent": round(
                100 * sum(r["changed"] for r in part) / sum(r["steps"] for r in part), 1
            ),
            "ms_median": round(float(np.median(ms)), 2),
            "ms_p99": round(float(np.percentile(ms, 99)), 2),
        }
        print(f"{name:40}{kind:8}", *(f"{k} {v}" for k, v in row.items()))
    reasons = ready(table[CHOSEN])
    print("ready:", "no, " + "; ".join(reasons) if reasons else "yes")
    out = REPO / "results" / "filter-check.json"
    out.write_text(json.dumps({"ready": not reasons, "filters": table}, indent=2) + "\n")
    return bool(reasons)


if __name__ == "__main__":
    raise SystemExit(main())
