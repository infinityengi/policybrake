# M3 safety filter: build plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to
> implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** build the one-step prediction filter, prove it on the demonstrations, and make the tuning run ready to launch.

**Architecture:** `arm_filter.py` holds the filter and knows only the arm model. `shift_sim.py` calls it as the last step before the
arms. The job and the launcher pass its settings on. Without settings nothing changes: that is V0.

**Tech stack:** Python 3.12, numpy, mujoco 3.8.1, gym-aloha 0.1.5, dm-control 1.0.41, pytest, the existing Colab launcher.

**Spec:** `docs/M3-FILTER.md` (design), `docs/SPEC.md` (limits, seeds, rules).

## Global constraints
- Margin 90% (80% is the only alternative). Range clip 0.04 rad. Prediction 10 physics steps. 6 bisection steps.
- Speed limits stay those of `SPEED_LIMIT` in `shift_sim.py`. Grippers are never changed.
- Tuning seeds 2500-2519, used for nothing else. No task here uses seeds from 3000 up.
- V0 must stay identical: no filter settings, no change in behavior or in the records.
- `just check` must not need MuJoCo. Simulator tests run with `just test-sim`, always with `MUJOCO_GL=egl`.
- Local simulator jobs run under `systemd-run --user -p MemoryMax=1500M` (see RUNBOOK: a runaway closed the app twice).
- No Colab job in this plan. Rehearsal and tuning each need Om's OK, a stated cost and a balance above 90.
- Work on branch `feat/arm-filter`. Commit after a task only if Om has allowed commits; no AI trailers.

## Review focus
Cases the design does not spell out. Each has a test in the task named.
1. A policy that outputs NaN: stop with a clear error, do not pass it on (task 1).
2. A second episode in the same environment: no command or counter left over from the first (task 3).
3. Finished environments that LeRobot keeps stepping without a seed: no crash and no record (task 3).
4. The filter was asked for but not active on the VM: the job fails instead of reporting V0 numbers as V2 (task 4).
5. A resumed run with another margin or model: batches never mix (task 5).

## Files
| File | Change |
|---|---|
| `scripts/colab/arm_filter.py` | new: the filter |
| `scripts/filter_check.py` | new: the demonstration tests, writes `results/filter-check.json` |
| `scripts/colab/shift_sim.py`, `shift_job.py`, `launch_shift.py` | call it, configure it, launch the tuning run |
| `tests/test_arm_filter.py` | new: simulator tests of the filter |
| `tests/test_shift_sim.py`, `tests/test_shift_job.py`, `justfile` | extended |

---

### Task 1: the filter

**Files:** create `scripts/colab/arm_filter.py`, `tests/test_arm_filter.py`; modify `justfile` (`test-sim` also runs the new file).

**Produces:**
```python
class ArmFilter:
    def __init__(self, model: mujoco.MjModel, limits: dict[str, float], margin: float = 0.9, model_error: float = 0.0)
    def reset(self, start: np.ndarray) -> None              # start: 14-value action of the start pose
    def __call__(self, action: np.ndarray, data: mujoco.MjData) -> np.ndarray   # 14 values
    def predict(self, action: np.ndarray, data: mujoco.MjData) -> np.ndarray    # 12 peaks, as a share of the limit
    def record(self) -> dict   # steps_changed, fallbacks, max_change_rad, ms_median, ms_p99
```
- `limits` is passed in, because `shift_sim` has another module name on the VM.
- Work on a copy of `model` with all contacts off. Copy only the first 16 values of `qpos` and `qvel` and the solver warm start
  from `data`; leave the cube at its default, so that it is never read.
- `model_error=e` scales motor strength by `1 - e` and joint friction, mass and inertia by `1 + e`: 0.2 is too sluggish, -0.2 too lively.
- Return `action` itself when nothing changes. Arm indices in an action: 0-5 and 7-12.

- [ ] **Step 1: write the failing tests** (`pytest.importorskip("gym_aloha")` as in `test_shift_sim.py`; helper `sim()` gives a fresh
  model and data in the start pose; `jump(j, rad)` is the start action with one value changed)

```python
def test_a_command_within_limits_passes_unchanged():
    assert f(START, d) is START
    assert f.record()["steps_changed"] == 0


@pytest.mark.parametrize("j, rad", [(0, 1.0), (1, 0.8), (2, 0.8), (3, 1.5), (4, 1.0), (5, 2.0)])
def test_a_jump_stays_below_the_limit(
    j, rad
):  # 50 control steps; peak = max |speed| / limit over all physics steps
    assert peak(raw) > 1 and peak(filtered) <= 1


def test_only_the_arm_concerned_is_changed_and_keeps_its_direction():
    want = jump(0, 1.0)
    want[1] += 0.2
    want[7] += 0.001
    want[6] = 0.7
    got = f(want, d)
    share = (got - START)[:2] / (want - START)[:2]
    assert 0 <= share[0] < 1 and share[0] == pytest.approx(share[1])
    assert np.array_equal(got[6:], want[6:])


def test_commands_keep_clear_of_the_joint_range():  # wrist angle, lower end -1.8675
    assert f(jump(4, -3.0), d)[4] >= -1.8675 + 0.04


def test_an_arm_that_is_already_too_fast_uses_the_fallback():
    d.qvel[0] = 2 * 2.8
    got = f(jump(0, 1.0), d)
    assert f.record()["fallbacks"] == 1
    assert f.predict(got, d)[0] <= f.predict(START, d)[0]


def test_prediction_changes_neither_the_simulation_nor_reads_the_cube():
    before = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.time
    a = f.predict(jump(0, 1.0), d)
    assert all(np.array_equal(x, y) for x, y in zip(before, (d.qpos, d.qvel, d.ctrl, d.time)))
    d.qpos[16:19] = [0, 5, 1]
    m.body("box").mass[0] = 9
    assert np.array_equal(f.predict(jump(0, 1.0), d), a)


def test_model_error_changes_the_prediction():
    assert (
        sluggish.predict(jump(0, 0.1), d)[0]
        < exact.predict(jump(0, 0.1), d)[0]
        < lively.predict(jump(0, 0.1), d)[0]
    )


def test_nan_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        f(START * np.nan, d)
```

- [ ] **Step 2:** run `just test-sim`. Expected: the new file fails with `No module named 'arm_filter'`, the 18 old tests pass.
- [ ] **Step 3: implement `ArmFilter`** following steps 1-4 of "Design" in `docs/M3-FILTER.md`. Bisect both arms in the same
  predictions: 6 rounds, one `s` per arm. In the fallback, choose per arm between `prev` and the measured position, whichever has the
  lower predicted peak, and count one fallback per control step.
- [ ] **Step 4:** run `just test-sim`. Expected: all pass. If a single-joint jump exceeds the limit, report the number; do not loosen the test.
- [ ] **Step 5:** run `just check`, then commit `feat: one-step prediction filter for the arms`.

### Task 2: the demonstration tests

**Files:** create `scripts/filter_check.py` (inline dependencies as in `demo_replay.py`), `results/filter-check.json`; add
`just filter-check DATASET_DIR`; modify the table in `docs/M3-FILTER.md`.

**Consumes:** `ArmFilter`; `demonstrations`, `scene`, `control`, `START`, `START_ACTION` from `demo_replay.py`.

- Sequences, 50 each: `smooth` = the demonstration; `jump100` and `jump32` = frames `k*per` to `(k+1)*per` of demonstration
  `(i + 7*k) % 50` for `k = 0, 1, ...` up to 400 frames. The cube starts at (0.2, 0.5, 0.05).
- Filters: none; rate limit; one gain per joint (85.5, 99.2, 46.1, 29.5, 25.2, 58.1 per second, measured on 27 Dec); prediction at 90% and
  80%; prediction at 90% with `model_error` 0.2 and -0.2. Rows 1b and 3a of the design table are abandoned variants: they stay in the
  table, marked as exploratory and not reproduced.
- Per filter and sequence type: sequences over a limit, worst speed / limit, share of steps changed, median and 99th percentile time.

- [ ] **Step 1:** write the script with 3 worker processes, so that it takes about 2 minutes, and the ready rule as
  `def ready(rows: dict) -> list[str]`, returning the reasons why the filter is not ready. The rule, for prediction at 90%:
  `smooth` 0 of 50 over and at most 2% of steps changed; `jump100` at most 1 of 50 over; `jump32` at most 15 of 50 over.
- [ ] **Step 2:** test `ready` in `tests/test_filter_check.py` without MuJoCo (import the simulator inside the functions that use it):
  the four limits exactly met give `[]`; each one exceeded by one step gives exactly one reason.
- [ ] **Step 3:** run it under the memory cap. Expected: exit 0 and `ready: yes`. **If not, stop and report. Do not change the rule.**
- [ ] **Step 4:** replace the exploratory numbers in the design's tables by those of `results/filter-check.json`.
- [ ] **Step 5:** run `just check`, then commit `feat: filter check on the demonstrations`.

### Task 3: the filter in the simulator

**Files:** modify `scripts/colab/shift_sim.py`, `scripts/colab/shift_job.py` (`install_patches`, `PTH`), `tests/test_shift_sim.py`.

**Produces:** `install(condition: str, episodes: Path, settings: str | None = None)`. `settings` is JSON such as
`{"margin": 0.9, "model_error": 0.0}`, taken from the environment variable `POLICYBRAKE_FILTER`; missing or empty means V0.
`install_patches` also copies `arm_filter.py` to `policybrake_filter.py`, which `install` imports only when there are settings.
A record then has the extra key `"filter"`: `ArmFilter.record()` plus the settings.

- Build the filter in the first `reset`, before `shift_model` runs. Call it on `self._late.pop(0)`, so after the delay.
  Reset it in every `reset` with the start pose.

- [ ] **Step 1: write the failing tests** (the `shifted` fixture's `build` gets an optional `settings` argument)

```python
def test_without_settings_the_record_is_the_old_one(shifted):         # keys exactly those of V0, no "filter"
def test_the_filter_prevents_an_overspeed_that_v0_has(shifted):      # the jump of test_overspeed_names_the_first_time
    assert r["violations"]["overspeed"] is None and r["filter"]["steps_changed"] > 0
def test_the_filter_acts_on_the_delayed_command(shifted):            # delay-severe, jump sent at step 0
    # ctrl equals the start pose for 10 steps; the first change comes at step 11 and is smaller than the jump
def test_gentle_motion_is_identical_with_and_without_the_filter(shifted):   # wiggle(t), 50 steps: qpos array_equal
def test_a_second_episode_starts_clean(shifted):                     # jump, reset(seed=1001), 5 still steps
    assert record["filter"]["steps_changed"] == 0 and record["filter"]["max_change_rad"] == 0
def test_finished_environments_are_filtered_but_not_recorded(shifted, tmp_path):   # reset() without seed, 5 jumps, no new file
```

- [ ] **Step 2:** run `just test-sim`. Expected: the new tests fail, because `install` takes no settings.
- [ ] **Step 3:** implement as above. Keep the guard against installing twice.
- [ ] **Step 4:** run `just test-sim` and `just check`. Expected: all pass, the 18 old simulator tests unchanged.
- [ ] **Step 5:** commit `feat: filtered episodes in the shifted simulator`.

### Task 4: the evaluation job

**Files:** modify `scripts/colab/shift_job.py`, `tests/test_shift_job.py` (the fake evaluation writes a `"filter"` entry when
`POLICYBRAKE_FILTER` is set).

**Produces:** job options `--margin {0.9,0.8}` (absent: V0), `--model-error {0.0,0.2}` and `--tune`;
`combine(metrics, records, condition, settings=None)`; `n_overspeed` and `n_filter_steps` in each result.

`TUNE = {"conditions": ["nominal", "camera-severe", "delay-severe"], "first_seed": 2500, "episodes": 20, "batch": 10}`

- [ ] **Step 1: write the failing tests**
  - `--tune` gives 12 units on seeds 2500-2519 and refuses other seeds, episodes, conditions or batch sizes, as `--protected` does.
  - `--tune` without `--margin`, `--model-error` without `--margin`, and `--protected` with `--margin` are errors. (Protected filter
    runs get their own mode once Om has decided where M3 runs.)
  - Seeds from 2000 up stay refused without `--tune` or `--protected`.
  - `combine` rejects records without `"filter"`, or with other settings, when settings are given; and records with it when none are.
  - A job without `--margin` removes an inherited `POLICYBRAKE_FILTER` from the environment of the evaluation.
- [ ] **Step 2:** run `uv run pytest -q tests/test_shift_job.py`. Expected: the new tests fail, the old ones pass.
- [ ] **Step 3:** implement. **Step 4:** run it again and `just check`. Expected: all pass.
- [ ] **Step 5:** commit `feat: tuning runs of the filter in the evaluation job`.

### Task 5: launcher, recipes and documents

**Files:** modify `scripts/colab/launch_shift.py` (`FILES` gets `arm_filter.py`), `tests/test_shift_job.py`, `justfile`,
`.project/RUNBOOK.md`, `.project/STATUS.md`, `.project/HANDOFF.md`, `.project/CHANGELOG.md`, `.project/logs/events.jsonl`.

**Produces:** `launch_shift.py --tune --margin 0.9 [--model-error 0.2]` and `--rehearse --margin 0.9`.

| Run | Tag, also its folder in `.local/` | Result | VM limit |
|---|---|---|---|
| margin 90% | `tune-m90` | `results/m3-tune-m90.json` | 1.6 h |
| margin 80% | `tune-m80` | `results/m3-tune-m80.json` | 1.6 h |
| 90%, sluggish model | `tune-m90-e20` | `results/m3-tune-m90-e20.json` | 1.6 h |
| rehearsal, CPU, seeds 1000-1001 | `rehearse-filter` | `.local/rehearse-filter/seed0/result.json` | 0.7 h |

- [ ] **Step 1: write the failing tests** against the fake Colab
  - A tuning run that loses its VM finishes with 6 cells of 20 episodes and repeats no fetched batch.
  - The same command with margin 0.8 afterwards runs all 12 batches again and leaves the first result untouched.
  - It needs the pilot's policies, as `--protected` does, and refuses a balance of 90 or less.
  - `tuning_verdict(runs: list[dict]) -> dict` returns `{"overspeed_episodes": n, "of": 120, "keep": n <= 6}`: 6 gives `True`, 7 `False`.
- [ ] **Step 2:** run them. Expected: they fail on the unknown option `--tune`.
- [ ] **Step 3:** implement, with recipes `just filter-rehearse` and `just filter-tune MARGIN *ARGS` (sleep blocked, like `just pilot`).
- [ ] **Step 4:** run `just check` and `just test-sim`. Expected: all pass.
- [ ] **Step 5:** update the documents: how to run it, cost (about 3 units per tuning run, estimate), and what is still open.
- [ ] **Step 6:** commit `feat: launcher for the filter's tuning runs`.

## After this plan, each with Om's OK
1. `just filter-rehearse` (about 0.05 units, estimate).
2. `just filter-tune 0.9` (about 3 units), then 0.8 only if more than 6 of 120 episodes have an overspeed.
3. The sluggish-model check (about 3 units). Fix the margin in SPEC, then decide where the protected runs go.
