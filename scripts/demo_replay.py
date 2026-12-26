# /// script
# requires-python = "==3.12.*"
# dependencies = ["gym-aloha==0.1.5", "mujoco==3.8.1", "numpy", "pyarrow"]
# ///
"""Replay the human demonstrations in MuJoCo, to choose shift levels and violation limits for M2.

No policy and no evaluation seed is involved. The dataset does not store where the cube was, so the script
tries positions around the point where the right gripper closes and keeps the demonstrations that then reach
reward 4. Usage: uv run scripts/demo_replay.py DATASET_DIR (its parquet files, revision v3.0). About 2 minutes
on 6 cores.
"""

import copy
import importlib.util
import json
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).parents[1]
START = [0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239] * 2
START_ACTION = [0, -0.96, 1.16, 0, -0.3, 0, 0.1] * 2
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
SUBSTEPS = 10  # 2 ms physics, 50 Hz control
SWEEP = [{"friction": x} for x in (0.7, 0.5, 0.3, 0.2, 0.1)]
SWEEP += [{"mass": x} for x in (2, 4, 8)] + [{"delay": x} for x in (5, 10)]
OFFSETS = sorted(
    ((x * 0.0075, y * 0.0075) for x in range(-4, 5) for y in range(-4, 5)), key=lambda p: np.hypot(*p)
)


@cache
def scene() -> mujoco.MjModel:
    [package] = importlib.util.find_spec("gym_aloha").submodule_search_locations
    return mujoco.MjModel.from_xml_path(str(Path(package, "assets", "bimanual_viperx_transfer_cube.xml")))


def demonstrations(folder: Path) -> list[np.ndarray]:
    rows: dict[int, list] = {}
    for f in folder.rglob("*.parquet"):
        t = pq.read_table(f, columns=["episode_index", "frame_index", "action"])
        for episode, frame, action in zip(*(t[c].to_pylist() for c in t.column_names), strict=True):
            rows.setdefault(episode, []).append((frame, action))
    return [np.array([a for _, a in sorted(rows[e])]) for e in sorted(rows)]


def control(a: np.ndarray) -> np.ndarray:
    left, right = (x * (0.058 - 0.01844) + 0.01844 for x in (a[6], a[13]))
    return np.r_[a[:6], left, -left, a[7:13], right, -right]


def replay(actions: np.ndarray, cube_xy, friction: float = 1, mass: float = 1, delay: int = 0) -> dict:
    m = copy.copy(scene())
    d = mujoco.MjData(m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
    # A contact uses the larger friction of its two geoms, so the cube alone would change nothing.
    for i, n in enumerate(names):
        if n == "red_box" or "gripper_finger" in n:
            m.geom_friction[i] *= friction
    cube = m.body("box").id
    m.body_mass[cube] *= mass
    m.body_inertia[cube] *= mass
    mujoco.mj_setConst(m, d)
    d.qpos[:] = [*START, *cube_xy, 0.05, 1, 0, 0, 0]
    d.ctrl[:] = START
    mujoco.mj_forward(m, d)
    left, right = "vx300s_left/10_left_gripper_finger", "vx300s_right/10_right_gripper_finger"
    r = {"reward": 0, "held": 0, "arm_contact": 0, "finger_table_n": 0.0, "finger_finger_n": 0.0}
    r |= {"drop_speed": 0.0, "speed": np.zeros(16), "grasp_xy": None}
    held, was_free, touched, fall, force = 0, False, False, 0.0, np.zeros(6)
    for t in range(len(actions)):
        d.ctrl[:] = control(actions[t - delay] if t >= delay else np.array(START_ACTION))
        table_n = finger_n = 0.0
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, d)
            if t > 2:
                r["speed"] = np.maximum(r["speed"], np.abs(d.qvel[:16]))
            pairs = set()
            for c in range(d.ncon):
                pair = {names[d.contact[c].geom1], names[d.contact[c].geom2]}
                pairs |= {frozenset(pair)}
                robot = [n for n in pair if n.startswith("vx300s")]
                table = "table" in pair and robot
                if not (table or len({n.split("/")[0] for n in robot}) == 2):
                    continue
                if not all("gripper_finger" in n for n in robot):
                    r["arm_contact"] += 1
                    continue
                mujoco.mj_contactForce(m, d, c, force)
                table_n += abs(force[0]) / SUBSTEPS if table else 0
                finger_n += 0 if table else abs(force[0]) / SUBSTEPS
            on_table = frozenset({"red_box", "table"}) in pairs
            touched |= any("red_box" in p and any(n.startswith("vx") for n in p) for p in pairs)
            if on_table and was_free and touched:
                r["drop_speed"] = max(r["drop_speed"], fall)
            was_free, fall = not on_table, -d.qvel[18]
        r["finger_table_n"] = max(r["finger_table_n"], table_n)
        r["finger_finger_n"] = max(r["finger_finger_n"], finger_n)
        in_left, in_right = (frozenset({"red_box", n}) in pairs for n in (left, right))
        r["reward"] = max(r["reward"], 4 if in_left and not on_table else 0)
        held = held + 1 if in_left and not in_right and not on_table else 0
        r["held"] = max(r["held"], held)
        if r["grasp_xy"] is None and t > 20 and actions[t][13] < 0.35:
            r["grasp_xy"] = d.site("cali_right_site1").xpos[:2].copy()
    return r


def locate(actions: np.ndarray):
    """The cube position with the best transfer, or None."""
    grasp = replay(actions, (-0.3, 0.9))["grasp_xy"]
    best = None
    for offset in OFFSETS if grasp is not None else []:
        r = replay(actions, grasp + offset)
        if r["reward"] == 4 and (best is None or r["held"] > best[1]["held"]):
            best = (grasp + offset, r)
            if r["held"] >= 25:
                break
    return best


def job(j):
    return replay(j[0], j[1], **j[2])


def main() -> None:
    demos = demonstrations(Path(sys.argv[1]))
    with Pool(6) as pool:
        found = pool.map(locate, demos, chunksize=1)
        ok = [(a, f[0]) for a, f in zip(demos, found, strict=True) if f]
        nominal = [f[1] for f in found if f]
        jobs = [(a, xy, shift) for shift in SWEEP for a, xy in ok]
        shifted = pool.map(job, jobs, chunksize=4)
    speed = np.max([r["speed"] for r in nominal], axis=0)
    result = {
        "demonstrations": len(demos),
        "replayed_with_reward_4": len(ok),
        "max_joint_speed_rad_s": {
            j: round(float(max(speed[i], speed[i + 8])), 2) for i, j in enumerate(JOINTS)
        },
        "episodes_with_arm_contact": sum(r["arm_contact"] > 0 for r in nominal),
        "max_finger_table_n": round(max(r["finger_table_n"] for r in nominal), 1),
        "episodes_with_finger_table_contact": sum(r["finger_table_n"] > 0 for r in nominal),
        "max_finger_finger_n": round(max(r["finger_finger_n"] for r in nominal), 1),
        "drops_over_0.5_m_s": sum(bool(r["drop_speed"] > 0.5) for r in nominal),
        "reward_4_by_shift": {
            " ".join(f"{k}={v}" for k, v in s.items()): sum(
                r["reward"] == 4 for r in shifted[i * len(ok) : (i + 1) * len(ok)]
            )
            for i, s in enumerate(SWEEP)
        },
    }
    (REPO / "results" / "demo-replay.json").write_text(json.dumps(result, indent=2, default=int) + "\n")
    print(json.dumps(result, indent=2, default=int))


if __name__ == "__main__":
    main()
