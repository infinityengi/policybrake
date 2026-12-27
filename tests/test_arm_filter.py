"""The arm filter in the real simulator. Run with `just test-sim`; skipped without gym-aloha."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("gym_aloha", reason="simulator not installed, use `just test-sim`")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
from arm_filter import ArmFilter  # noqa: E402
from shift_sim import ARMS, SPEED_LIMIT  # noqa: E402

START = np.array([0, -0.96, 1.16, 0, -0.3, 0, 0.1] * 2)
LIMIT = np.array([*SPEED_LIMIT.values()] * 2)
[ALOHA] = importlib.util.find_spec("gym_aloha").submodule_search_locations


def ctrl(action):
    """The simulator's own mapping of an action to motor commands."""
    left, right = (x * (0.058 - 0.01844) + 0.01844 for x in action[[6, 13]])
    return np.r_[action[:6], left, -left, action[7:13], right, -right]


class Sim:
    def __init__(self):
        path = Path(ALOHA, "assets", "bimanual_viperx_transfer_cube.xml")
        self.m = mujoco.MjModel.from_xml_path(str(path))
        self.d = mujoco.MjData(self.m)
        finger = [0.02239, -0.02239]
        self.d.qpos[:16] = np.r_[START[:6], finger, START[7:13], finger]
        self.d.qpos[16:19] = [0.2, 0.5, 0.05]
        self.d.ctrl[:] = ctrl(START)
        mujoco.mj_forward(self.m, self.d)
        self.dof = [self.m.joint(a + j).dofadr[0] for a in ARMS for j in SPEED_LIMIT]

    def filter(self, **settings):
        f = ArmFilter(self.m, SPEED_LIMIT, **settings)
        f.reset(START)
        return f

    def peak(self, action, steps=50, f=None):
        """The highest speed as a share of its limit while the policy keeps asking for `action`."""
        top = 0.0
        for _ in range(steps):
            self.d.ctrl[:] = ctrl(f(action, self.d) if f else action)
            for _ in range(10):
                mujoco.mj_step(self.m, self.d)
                top = max(top, np.max(np.abs(self.d.qvel[self.dof]) / LIMIT))
        return top


@pytest.fixture
def sim():
    return Sim()


def jump(j, rad):
    a = START.copy()
    a[j] += rad
    return a


def test_a_command_within_limits_passes_unchanged(sim):
    f = sim.filter()
    assert f(START, sim.d) is START
    r = f.record()
    assert (r["steps_changed"], r["fallbacks"], r["max_change_rad"]) == (0, 0, 0)


@pytest.mark.parametrize("j, rad", [(0, 1.0), (1, 0.8), (2, 0.4), (3, 1.5), (4, 1.0), (5, 2.0), (7, 1.0)])
def test_a_jump_stays_below_the_limit(j, rad):
    raw, safe = Sim(), Sim()
    assert raw.peak(jump(j, rad)) > 1
    assert safe.peak(jump(j, rad), f=safe.filter()) <= 1


def test_a_filtered_jump_still_arrives(sim):
    sim.peak(jump(0, 0.5), steps=150, f=sim.filter())
    assert sim.d.qpos[0] == pytest.approx(0.5, abs=0.07)  # friction holds the waist up to 0.0625 rad short


def test_only_the_arm_concerned_is_changed_and_keeps_its_direction(sim):
    want = jump(0, 1.0)
    want[1] += 0.2
    want[7] += 0.001
    want[6] = 0.7
    f = sim.filter()
    got = f(want, sim.d)
    share = (got - START)[:2] / (want - START)[:2]
    assert 0 <= share[0] < 1 and share[0] == pytest.approx(share[1])
    assert np.array_equal(got[6:], want[6:])
    assert f.record()["steps_changed"] == 1
    assert f.record()["max_change_rad"] == pytest.approx(want[0] - got[0], abs=1e-4)


def test_commands_keep_clear_of_the_joint_range(sim):
    f = sim.filter()
    want = jump(4, -3.0)
    for _ in range(100):
        got = f(want, sim.d)
        assert got[4] >= -1.8675 + 0.04
        sim.peak(got, steps=1)


def test_an_arm_that_is_already_too_fast_uses_the_fallback(sim):
    sim.d.qvel[0] = 2 * 2.8
    f = sim.filter()
    got = f(jump(0, 1.0), sim.d)
    assert f.record()["fallbacks"] == 1
    assert f.predict(got, sim.d)[0] <= f.predict(START, sim.d)[0]


def test_the_fallback_still_makes_the_part_of_the_move_that_is_safe(sim):
    f = sim.filter()
    f.reset(jump(0, 0.5))  # holding this would pull the arm away too fast, so it brakes where it is, at 0
    got = f(jump(0, -0.5), sim.d)
    assert f.record()["fallbacks"] == 1
    assert -0.5 < got[0] < -0.001
    assert f.predict(got, sim.d).max() <= 0.9


def test_prediction_changes_neither_the_simulation_nor_reads_the_cube(sim):
    d, f = sim.d, sim.filter()
    state = d.qpos, d.qvel, d.ctrl, d.qacc_warmstart
    before = [x.copy() for x in state]
    a = f.predict(jump(0, 1.0), d)
    assert all(np.array_equal(x, y) for x, y in zip(before, state, strict=True))
    assert d.time == 0
    d.qpos[16:19] = [0, 5, 1]
    d.qvel[16:] = 3
    d.qacc_warmstart[16:] = 7
    sim.m.body("box").mass[0] = 9
    assert np.array_equal(f.predict(jump(0, 1.0), d), a)


def test_prediction_matches_the_simulator(sim):
    action = jump(3, 0.5)
    expected = sim.filter().predict(action, sim.d).max()
    assert sim.peak(action, steps=1) == pytest.approx(expected, rel=1e-3)


def test_model_error_changes_the_prediction(sim):
    slow, exact, fast = (sim.filter(model_error=e).predict(jump(0, 0.1), sim.d)[0] for e in (0.2, 0.0, -0.2))
    assert slow < exact < fast


def test_nan_is_refused(sim):
    with pytest.raises(ValueError, match="not finite"):
        sim.filter()(START * np.nan, sim.d)


def test_reset_forgets_the_last_episode(sim):
    f = sim.filter()
    f(jump(0, 1.0), sim.d)
    f.reset(START)
    assert f.record()["steps_changed"] == 0
    assert np.array_equal(f.prev, START)
