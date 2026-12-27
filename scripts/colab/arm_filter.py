"""Safety filter for the two arms: predict one control step ahead and shrink commands that are too fast.

Design and limits: docs/M3-FILTER.md. `shift_job.py` copies this file into the evaluation's environment as
`policybrake_filter`. The filter knows the arms only, never the cube or the shift.
"""

import copy
import time

import mujoco
import numpy as np

ARMS = ("vx300s_left/", "vx300s_right/")
ARM_ACTIONS = np.array([[0, 1, 2, 3, 4, 5], [7, 8, 9, 10, 11, 12]])  # 6 and 13 are the grippers
ROBOT = 16  # the first 16 positions and speeds: two arms with two fingers each, then the cube
RANGE_MARGIN = 0.04  # rad; the violation starts at 0.02
SUBSTEPS = 10  # physics steps of 2 ms in one control step
BISECTIONS = 6


class ArmFilter:
    def __init__(
        self,
        model: mujoco.MjModel,
        limits: dict[str, float],
        margin: float = 0.9,
        model_error: float = 0.0,
    ):
        """`limits`: rad/s per joint. `model_error` 0.2 predicts an arm 20% too sluggish, -0.2 too lively."""
        self.m = m = copy.copy(model)
        self.d = mujoco.MjData(m)
        self.margin, self.model_error = margin, model_error
        self.limit = np.array([*limits.values()] * 2)
        joints = [m.joint(arm + name) for arm in ARMS for name in limits]
        self.qpos = np.array([j.qposadr[0] for j in joints])
        self.dof = np.array([j.dofadr[0] for j in joints])
        low, high = np.array([j.range for j in joints]).T
        self.low, self.high = low + RANGE_MARGIN, high - RANGE_MARGIN
        m.geom_contype[:] = m.geom_conaffinity[:] = 0
        if model_error:
            m.actuator_gainprm[:, 0] *= 1 - model_error
            m.actuator_biasprm[:, 1] *= 1 - model_error
            m.dof_frictionloss[:ROBOT] *= 1 + model_error
            m.body_mass[:] *= 1 + model_error
            m.body_inertia[:] *= 1 + model_error
            mujoco.mj_setConst(m, self.d)

    def reset(self, start: np.ndarray) -> None:
        self.prev = np.array(start, dtype=float)
        self.changed = self.fallbacks = 0
        self.max_change = 0.0
        self.ms: list[float] = []

    def predict(self, action: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        """Highest speed of each arm joint in the next control step, as a share of its limit."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)  # the cube stays at the model's default
        d.qpos[:ROBOT], d.qvel[:ROBOT] = data.qpos[:ROBOT], data.qvel[:ROBOT]
        d.qacc_warmstart[:ROBOT] = data.qacc_warmstart[:ROBOT]
        fingers = [x * (0.058 - 0.01844) + 0.01844 for x in (action[6], action[13])]  # as gym-aloha does
        d.ctrl[:] = np.r_[action[:6], fingers[0], -fingers[0], action[7:13], fingers[1], -fingers[1]]
        peak = np.zeros(len(self.dof))
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, d)
            peak = np.maximum(peak, np.abs(d.qvel[self.dof]))
        return peak / self.limit

    def _arm_peaks(self, action: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        return self.predict(action, data).reshape(2, -1).max(axis=1)

    def __call__(self, action: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        if not np.all(np.isfinite(action)):
            raise ValueError(f"action is not finite: {action}")
        t = time.perf_counter()
        safe = self._filter(np.asarray(action), data)
        self.ms.append(1000 * (time.perf_counter() - t))
        change = float(np.max(np.abs(safe - action)))
        self.changed += change > 0
        self.max_change = max(self.max_change, change)
        self.prev = np.array(safe, dtype=float)
        return safe if change else action

    def _filter(self, action: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        want = np.array(action, dtype=float)
        want[ARM_ACTIONS.ravel()] = np.clip(want[ARM_ACTIONS.ravel()], self.low, self.high)
        fast = self._arm_peaks(want, data) > self.margin
        if not fast.any():
            return want

        def mix(share: np.ndarray) -> np.ndarray:
            """The previous command plus a share of the change, one share per arm."""
            a = want.copy()
            for arm, s in zip(ARM_ACTIONS, share, strict=True):
                if s < 1:
                    a[arm] = self.prev[arm] + s * (want[arm] - self.prev[arm])
            return a

        low, high = np.where(fast, 0.0, 1.0), np.ones(2)
        hold = self._arm_peaks(mix(low), data)
        stuck = fast & (hold > self.margin)
        for _ in range(BISECTIONS):
            mid = (low + high) / 2
            too_fast = self._arm_peaks(mix(mid), data) > self.margin
            low, high = np.where(too_fast, low, mid), np.where(too_fast, mid, high)
        safe = mix(np.where(stuck, 0.0, low))
        if stuck.any():  # holding is too fast as well: brake at the measured position if that is slower
            self.fallbacks += 1
            here = safe.copy()
            here[ARM_ACTIONS] = data.qpos[self.qpos].reshape(2, -1)
            slower = self._arm_peaks(here, data) < hold
            for i in np.flatnonzero(stuck & slower):
                safe[ARM_ACTIONS[i]] = here[ARM_ACTIONS[i]]
        return safe

    def record(self) -> dict:
        ms = self.ms or [0.0]
        return {
            "margin": self.margin,
            "model_error": self.model_error,
            "steps_changed": self.changed,
            "fallbacks": self.fallbacks,
            "max_change_rad": round(self.max_change, 4),
            "ms_median": round(float(np.median(ms)), 3),
            "ms_p99": round(float(np.percentile(ms, 99)), 3),
        }
