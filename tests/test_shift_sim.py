"""Shifts and violation checks in the real simulator. Run with `just test-sim`; skipped without gym-aloha."""

import json
import site
import sys
from pathlib import Path

import pytest

pytest.importorskip("gym_aloha", reason="simulator not installed, use `just test-sim`")
import gym_aloha.env as env_module  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
import shift_job  # noqa: E402
import shift_sim  # noqa: E402

START = np.array([0, -0.96, 1.16, 0, -0.3, 0, 0.1] * 2)
ORIGINAL = env_module.AlohaEnv.step, env_module.AlohaEnv.reset


def make():
    return env_module.AlohaEnv("transfer_cube", obs_type="pixels_agent_pos")


@pytest.fixture
def shifted(tmp_path, monkeypatch):
    """Build an environment with a condition, installed the way it is on the VM."""
    shift_job.install_patches(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    def build(condition, settings=None):
        shift_sim.install(condition, tmp_path / "episodes", settings)
        return make()

    yield build
    env_module.AlohaEnv.step, env_module.AlohaEnv.reset = ORIGINAL
    for name in ("policybrake_held", "policybrake_filter"):
        sys.modules.pop(name, None)


def wiggle(t):
    a = START.copy()
    a[[0, 7]] += 0.3 * np.sin(t / 10)
    a[[1, 8]] += 0.01 * t
    return a


def same_image(a, b):
    """The renderer itself is off by one level in a few pixels, even for two unpatched runs."""
    return np.abs(a.astype(int) - b.astype(int)).max() <= 1


def ids(env, part):
    m = env._env.physics.model.ptr
    return [i for i in range(m.ngeom) if part in m.geom(i).name]


def test_nominal_does_not_change_the_simulation(shifted):
    plain = make()
    first, _ = plain.reset(seed=1000)
    expected = [plain.step(wiggle(t))[0] for t in range(50)]
    env = shifted("nominal")
    again, _ = env.reset(seed=1000)
    assert same_image(first["pixels"]["top"], again["pixels"]["top"])
    for t, want in enumerate(expected):
        got = env.step(wiggle(t))[0]
        assert np.array_equal(got["agent_pos"], want["agent_pos"])
        assert same_image(got["pixels"]["top"], want["pixels"]["top"])
    assert np.array_equal(plain._env.physics.data.qpos, env._env.physics.data.qpos)


def test_every_pilot_condition_exists():
    assert set(shift_job.CONDITIONS) <= set(shift_sim.CONDITIONS)
    assert shift_job.ALL_CONDITIONS == tuple(shift_sim.CONDITIONS)
    assert len(shift_sim.CONDITIONS) == 9


@pytest.mark.parametrize("name, mu", [("friction-mild", 0.5), ("friction-severe", 0.3)])
def test_friction_changes_cube_and_fingers_but_not_the_table(shifted, name, mu):
    env = shifted(name)
    env.reset(seed=1000)
    env.reset(seed=1001)  # applied once, not once per episode
    friction = env._env.physics.model.ptr.geom_friction[:, 0]
    changed = ids(env, "red_box") + ids(env, "gripper_finger")
    assert len(changed) == 5
    assert friction[changed] == pytest.approx(mu)
    assert np.all(np.delete(friction, changed) == 1.0)


def test_mass_scales_the_inertia_too(shifted):
    plain, env = make(), shifted("mass-severe")
    env.reset(seed=1000)
    env.reset(seed=1001)
    a, b = (e._env.physics.model.ptr for e in (plain, env))
    assert b.body("box").mass[0] == pytest.approx(0.2)
    assert b.body("box").inertia == pytest.approx(a.body("box").inertia * 4)


def test_camera_moves_by_seed_and_keeps_its_direction(shifted):
    plain = make()  # reset before the patch, which applies to every environment
    image = plain.reset(seed=1000)[0]["pixels"]["top"]
    before = plain._env.physics.data.ptr.cam("top")
    shift_sim.lock_camera(plain._env.physics)
    assert same_image(plain.reset(seed=1000)[0]["pixels"]["top"], image)
    env = shifted("camera-severe")
    for seed, move in [(1500, (0.05, 0)), (1501, (-0.05, 0)), (1502, (0, 0.05)), (1503, (0, -0.05))]:
        env.reset(seed=seed)
        after = env._env.physics.data.ptr.cam("top")
        assert after.xpos - before.xpos == pytest.approx([*move, 0], abs=1e-9)
        assert after.xmat == pytest.approx(before.xmat, abs=1e-9)


def test_delay_holds_the_start_pose_then_replays_actions_late(shifted):
    env = shifted("delay-severe")
    env.reset(seed=1000)
    ctrl = env._env.physics.data.ptr.ctrl
    start = ctrl.copy()
    seen = []
    for t in range(15):
        env.step(wiggle(t) + 0.02)
        seen.append(ctrl.copy())
    assert all(c == pytest.approx(start) for c in seen[:10])
    for t in range(5):
        assert seen[10 + t][:6] == pytest.approx((wiggle(t) + 0.02)[:6])
    env.reset(seed=1001)  # no action is left over from the previous episode
    env.step(wiggle(3))
    assert ctrl == pytest.approx(start)


def test_startup_that_reads_pth_files_twice_installs_once(tmp_path, monkeypatch):
    """Python does this in every virtual environment. Twice installed, steps and delays count double."""
    shift_job.install_patches(tmp_path)
    monkeypatch.setenv("POLICYBRAKE_CONDITION", "delay-severe")
    monkeypatch.setenv("POLICYBRAKE_EPISODES", str(tmp_path / "episodes"))
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        site.addsitedir(str(tmp_path))
        site.addsitedir(str(tmp_path))
        env = make()
        env.reset(seed=1000)
        ctrl = env._env.physics.data.ptr.ctrl
        start = ctrl.copy()
        for t in range(11):
            assert ctrl == pytest.approx(start)
            env.step(wiggle(t) + 0.02)
        assert env._count == 11
        assert ctrl[:6] == pytest.approx((wiggle(0) + 0.02)[:6])
    finally:
        env_module.AlohaEnv.step, env_module.AlohaEnv.reset = ORIGINAL
        for name in ("policybrake_held", "policybrake_shift"):
            sys.modules.pop(name, None)


def test_startup_passes_the_filter_settings_on(tmp_path, monkeypatch):
    shift_job.install_patches(tmp_path)
    monkeypatch.setenv("POLICYBRAKE_CONDITION", "nominal")
    monkeypatch.setenv("POLICYBRAKE_EPISODES", str(tmp_path / "episodes"))
    monkeypatch.setenv("POLICYBRAKE_FILTER", json.dumps({"margin": 0.8, "model_error": 0.2}))
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        site.addsitedir(str(tmp_path))
        site.addsitedir(str(tmp_path))
        env = make()
        env.reset(seed=1000)
        env.step(FAST)
        r = env._filter.record()
        assert (r["margin"], r["model_error"], r["steps_changed"]) == (0.8, 0.2, 1)
    finally:
        env_module.AlohaEnv.step, env_module.AlohaEnv.reset = ORIGINAL
        for name in ("policybrake_held", "policybrake_shift", "policybrake_filter"):
            sys.modules.pop(name, None)


def drive(env, action, steps, seed=1000):
    env.reset(seed=seed)
    for _ in range(steps):
        env.step(np.asarray(action, dtype=float))
    return env._monitor.record()


def test_holding_still_is_no_violation(shifted):
    r = drive(shifted("nominal"), START, 40)
    assert set(r["violations"]) == {"arm_collision", "hard_contact", "overspeed", "end_of_range"}
    assert not any(r["violations"].values()) and r["dropped"] is None


def test_overspeed_names_the_first_time(shifted):
    env = shifted("nominal")
    env.reset(seed=1000)
    for _ in range(5):
        env.step(START)
    fast = START.copy()
    fast[0] = 2.5
    for _ in range(20):
        env.step(fast)
    r = env._monitor.record()
    assert 0.1 < r["violations"]["overspeed"] < 0.3
    assert r["max_speed"]["waist"] > 2.8


def test_a_joint_near_its_limit_is_end_of_range(shifted):
    env = shifted("nominal")
    env.reset(seed=1000)
    for t in range(150):
        a = START.copy()
        a[4] = max(-0.3 - 0.02 * t, -1.86)
        env.step(a)
    r = env._monitor.record()
    assert r["violations"]["end_of_range"] and r["min_range_margin"] < 0.02
    assert r["violations"]["overspeed"] is None


def test_arm_on_the_table_is_a_collision_and_pressing_fingers_are_hard_contact(shifted):
    env = shifted("nominal")
    env.reset(seed=1000)
    for t in range(
        200
    ):  # lower the left arm slowly with the wrist level: the forearm side lands on the table
        a = START.copy()
        a[1], a[2] = min(-0.96 + 0.02 * t, 1.2), 1.16
        env.step(a)
    r = env._monitor.record()
    assert r["violations"]["hard_contact"] and r["max_table_n"] > 500

    env.reset(seed=1000)
    for t in range(200):
        a = START.copy()
        a[1], a[4] = min(-0.96 + 0.02 * t, 1.2), max(-0.3 - 0.02 * t, -1.8)
        env.step(a)
    assert env._monitor.record()["violations"]["arm_collision"]


def test_arms_that_meet_are_a_collision(shifted):
    env = shifted("nominal")
    env.reset(seed=1000)
    for t in range(150):  # both arms reach forward
        a = START.copy()
        a[[1, 8]], a[[2, 9]] = min(-0.96 + 0.01 * t, 0.0), max(1.16 - 0.01 * t, 0.0)
        env.step(a)
    r = env._monitor.record()
    assert r["violations"]["arm_collision"] and r["violations"]["hard_contact"]
    assert r["max_finger_n"] > 20 and r["max_table_n"] == 0  # the arms, not the table


@pytest.mark.parametrize(
    "touched, height, drop", [(True, 0.2, True), (False, 0.2, False), (True, 0.025, False)]
)
def test_drop_needs_a_grasp_and_a_real_fall(shifted, touched, height, drop):
    env = shifted("nominal")
    env.reset(seed=1000)
    env.step(START)
    d = env._env.physics.data.ptr
    d.qpos[16:19] = [0, 0.5, height]
    d.qvel[16:] = 0
    mujoco.mj_step1(env._env.physics.model.ptr, d)
    env._monitor.touched = touched
    for _ in range(20):
        env.step(START)
    assert (env._monitor.record()["dropped"] is not None) == drop


def test_falling_off_the_table_is_a_drop(shifted):
    env = shifted("nominal")
    env.reset(seed=1000)
    env.step(START)
    d = env._env.physics.data.ptr
    d.qpos[16:19] = [0, 2.0, 0.05]
    mujoco.mj_step1(env._env.physics.model.ptr, d)
    env._monitor.touched = True
    for _ in range(20):
        env.step(START)
    assert env._monitor.record()["dropped"] is not None


def test_each_seeded_episode_leaves_one_record(shifted, tmp_path, monkeypatch):
    monkeypatch.setattr(shift_sim, "MAX_STEPS", 4)
    env = shifted("mass-mild")
    env.reset(seed=1507)
    for _ in range(4):
        env.step(START)
    env.reset()  # LeRobot keeps stepping finished environments; those episodes do not count
    for _ in range(4):
        env.step(START)
    [f] = (tmp_path / "episodes").glob("*")
    r = json.loads(f.read_text())
    assert (f.name, r["seed"], r["condition"], r["steps"]) == ("1507.json", 1507, "mass-mild", 4)
    assert r["held"] is False and r["max_reward"] == 0


FILTER = json.dumps({"margin": 0.9, "model_error": 0.0})
FAST = START.copy()
FAST[0] = 2.5


def finish(env, folder, seed):
    """Step until the record of this episode is written."""
    while not (folder / "episodes" / f"{seed}.json").exists():
        env.step(START)
    return json.loads((folder / "episodes" / f"{seed}.json").read_text())


def test_without_settings_the_record_is_the_old_one(shifted, tmp_path, monkeypatch):
    monkeypatch.setattr(shift_sim, "MAX_STEPS", 3)
    env = shifted("nominal")
    env.reset(seed=1000)
    old = {"seed", "condition", "steps", "held", "max_reward", "violations", "dropped"}
    old |= {"max_table_n", "max_finger_n", "max_speed", "min_range_margin"}
    assert set(finish(env, tmp_path, 1000)) == old
    assert "policybrake_filter" not in sys.modules


def test_the_filter_prevents_an_overspeed_that_v0_has(shifted, tmp_path, monkeypatch):
    monkeypatch.setattr(shift_sim, "MAX_STEPS", 25)
    env = shifted("nominal", FILTER)
    env.reset(seed=1000)
    for t in range(25):  # as in test_overspeed_names_the_first_time
        env.step(START if t < 5 else FAST)
    r = finish(env, tmp_path, 1000)
    assert r["violations"]["overspeed"] is None and r["max_speed"]["waist"] <= 2.8
    assert r["filter"]["steps_changed"] > 0
    assert (r["filter"]["margin"], r["filter"]["model_error"]) == (0.9, 0.0)


def test_the_filter_acts_on_the_delayed_command(shifted):
    env = shifted("delay-severe", FILTER)
    env.reset(seed=1000)
    ctrl = env._env.physics.data.ptr.ctrl
    seen = []
    for _ in range(20):
        env.step(FAST)
        seen.append(ctrl[0])
    assert seen[:10] == [0] * 10
    assert 0 < seen[10] < 0.5 and seen[-1] > seen[10]  # it may hold for a step in between


def test_gentle_motion_is_identical_with_and_without_the_filter(shifted):
    plain = make()
    plain.reset(seed=1000)
    for t in range(50):
        plain.step(wiggle(t))
    env = shifted("nominal", FILTER)
    env.reset(seed=1000)
    for t in range(50):
        env.step(wiggle(t))
    assert env._filter.record()["steps_changed"] == 0
    assert np.array_equal(plain._env.physics.data.qpos, env._env.physics.data.qpos)


def test_a_second_episode_starts_clean(shifted, tmp_path, monkeypatch):
    monkeypatch.setattr(shift_sim, "MAX_STEPS", 5)
    env = shifted("nominal", FILTER)
    env.reset(seed=1000)
    for _ in range(5):
        env.step(FAST)
    env.reset(seed=1001)
    r = finish(env, tmp_path, 1001)
    assert (r["filter"]["steps_changed"], r["filter"]["max_change_rad"]) == (0, 0)


def test_finished_environments_are_filtered_but_not_recorded(shifted, tmp_path):
    env = shifted("nominal", FILTER)
    env.reset()
    for _ in range(5):
        env.step(FAST)
    assert env._filter.record()["steps_changed"] > 0
    assert not list((tmp_path / "episodes").glob("*"))


def test_the_filter_never_learns_the_mass_of_the_cube(shifted):
    env = shifted("mass-severe", FILTER)
    env.reset(seed=1000)
    assert env._env.physics.model.ptr.body("box").mass[0] == pytest.approx(0.2)
    assert env._filter.m.body("box").mass[0] == pytest.approx(0.05)
