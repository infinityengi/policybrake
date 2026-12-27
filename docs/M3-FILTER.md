# M3 safety filter (V2): design

Status: approved by Om on 27 Dec 2026, not built yet. `docs/SPEC.md` is updated.

## Purpose
V2 puts a filter between the policy and the arms. It changes a command only when that command would break a limit,
and as little as possible. M3 then measures what this does to violations and to task success.

The filter's first job is overspeed. In the pilot, 42 of 43 episodes with a violation had one, and in 39 of those 42 it began where
the policy switched to a new action chunk. The protected M2 runs showed the same pattern, but no choice below is tuned on them.

## Scope
- In: speed of the 12 arm joints, and joint range.
- Out: grippers, contact forces, and collisions with the table or the other arm. No arm collision occurred in M2, so
  a collision filter could not show a benefit here. All four violations are still counted for V2 as for V0.
- Out: any guarantee. This filter is tested, not proven, and only in simulation.

## What the tests showed
The arms follow position commands through stiff motors and joint friction, without damping. A joint sticks, then slips, so
its speed is not "command change divided by time".

Tested on the human demonstrations in MuJoCo, on the laptop: no policy and no evaluation seed. To imitate chunk switches, pieces of
different demonstrations were joined every 100 steps (as ACT) or 32 steps (as diffusion). Exploratory runs, not results.

| Filter | Sequences over a limit, jump every 100 steps | Every 32 steps | Worst speed / limit | Steps changed on smooth demonstrations |
|---|---|---|---|---|
| None | 17 of 17 | 17 of 17 | 36.1 | - |
| 1. Rate limit on the command | 17 of 17 | 17 of 17 | 4.5 | 0% |
| 1b. The same, ramped inside each control step | 10 of 10 | 10 of 10 | 3.4 | 0% |
| 2. One-gain speed model (simple CBF-QP) | 17 of 17 | 17 of 17 | 1.5 | 14% |
| 3a. Prediction, each joint scaled separately | 6 of 10 | 10 of 10 | 1.8 | 0.3% |
| **3b. Prediction, each arm scaled as a whole** | **1 of 50** | **15 of 50** | **2.0** | **0.9%** |
| 3b, aiming at 80% of the limit | 1 of 50 | 8 of 50 | 1.4 | 1.3% |

- Rows 1 to 2 aim at the full limit, rows 3a and 3b at 90% of it. At 80%, filter 2 still failed in 6 of 17 and 13 of 17.
- These jumps are harsher than real ones: up to 36 times the limit, against 5.9 at most in the pilot (typically 1 to 3).
- Filter 2 also stalls the strong joints: the waist reached only 8% of its limit.
- Row 3b uses all 50 demonstrations and the fallback described below; the other rows are smaller samples, so compare them roughly.
- **3b does not remove every overspeed.** Most of what is left comes with a jump every 0.64 s, as the diffusion policy could make. It looks only
  20 ms ahead, so it probably allows motions that it cannot stop in time (not checked). Looking 40 ms ahead did not help (tested with 3a only).
- **The arm model matters.** Tested on 25 sequences per type with a wrong model (motor strength, joint friction and arm mass each off by 20%):

| Model compared with the simulated arm | Over a limit, every 100 steps | Every 32 steps | Worst | Steps changed on smooth demonstrations |
|---|---|---|---|---|
| Too sluggish | 25 of 25 | 25 of 25 | 2.8 | 0.8% |
| Too lively | 0 of 25 | 2 of 25 | 1.2 | 6.7% |

  A model that is too lively errs on the safe side but interferes more. The design uses the correct model.

## Approaches
1. **Rate limit.** Simplest and needs no model, but does not hold the limit here.
2. **CBF-QP with one gain per joint**, as SPEC said before. With only speed and range limits it reduces to clipping each joint.
   It misses stick-slip and the pull of one joint on another.
3. **One-step prediction (recommended).** Simulate the arms 20 ms ahead and shrink the command until the predicted speed fits. It holds
   the limit best and hardly changes smooth motion, but depends on a good arm model.

Om chose approach 3. SPEC named a CBF-QP first and was changed before any M3 run.

## Design
At every control step (20 ms), with measured joint positions and speeds, the new command `want` and the last sent command `prev`:

1. Clip `want` to the joint range minus 0.04 rad (the violation starts at 0.02 rad).
2. Predict 10 physics steps with `want`. If every joint stays below 90% of its speed limit, send `want` unchanged.
3. Otherwise, for each arm that exceeds it, send `prev + s * (want - prev)`, with the largest `s` between 0 and 1 that fits
   (6 bisection steps). All six joints share `s`, so the arm keeps its direction. The other arm is not touched.
4. If even `s = 0` does not fit, send either `prev` or the measured position, whichever is predicted slower. Count this as a fallback.

- **Position in the chain:** last, directly before the arms, after any action delay. A delayed command is checked against the arm's
  state when it arrives.
- **What the model knows:** the two arms only. It does not know the cube, its mass or friction, the camera shift or the delay.
- **With the alarm (V3):** the alarm's stop-and-hold command goes through the filter like any other.
- **The policy is unchanged.** It sees the filtered motion through its normal observations and is not told about the filter.
- **Recorded per episode:** steps changed, fallbacks, largest change in rad, and filter time per step (median and 99th percentile).
  In the tests: 0.14 ms median, 1.2 ms at the 99th percentile, on the laptop.

### Known optimism
The model and the simulated arm are the same, which no real robot offers. V2 is therefore a best case. As a sensitivity check,
V2 is also run on the tuning seeds with the 20% sluggish model (120 more episodes, about 3 units, estimate), reported next to the main result.

## Settings and seeds
- One setting can be tuned: the 90% margin. Limits and violation definitions stay as in SPEC.
- Tuning seeds: 2500-2519, used for nothing else. The alarm's calibration then uses 2000-2499. Never 3000 and up.
- Tuning run: nominal, camera-severe and delay-severe, both policies, 20 episodes each = 120 episodes, about 3 units (estimate).
- Rule, fixed now: keep 90% if at most 6 of the 120 episodes (5%) have an overspeed. Otherwise test 80% once, and use whichever has
  fewer. Success rates are reported but do not decide. The margin is then fixed in SPEC, before any protected V2 run.

## Build and tests
- `scripts/colab/arm_filter.py`: the filter, with no knowledge of LeRobot. `shift_sim.py` calls it when a version with a filter is chosen.
- `scripts/filter_check.py`: the demonstration tests above as a tracked script, so that the table can be reproduced.
- Tests in the real simulator (`just test-sim`):
  - a command within limits passes unchanged, bit for bit;
  - a large jump stays below the limit, and only the arm concerned is changed;
  - with the filter off, episodes are identical to V0;
  - the fallback works from a state that is already too fast;
  - the prediction does not alter the simulation, and never reads the cube.
- Ready for the tuning run when: no smooth demonstration exceeds a limit, at most 2% of their steps are changed, and
  `filter_check.py` gives no more sequences over a limit than row 3b (1 and 15 of 50).

## How V2 is judged
Paired with V0 on the same seeds (exact McNemar): episodes with a violation, held transfers and safe successes, with exact intervals.
A result where violations fall but held transfers fall too is reported as such. No target is set.

## Cost
Protected V2 runs: 900 episodes, about 21 units (estimate from M2). With 113.5 units and a reserve of 90, only 23.5 are free. Tuning
(3 units, or 6 if 80% is tested too), the sensitivity check (3) and V2 (21) need 27 to 30, so they do not all fit. Where M3 runs is decided after the tuning run. This design needs no Colab until then.

## Decisions (approved by Om, 27 Dec 2026)
1. One-step prediction (approach 3) replaces the CBF-QP in SPEC.
2. Collision avoidance is left out of the first version.
3. Seeds 2500-2519 are reserved for tuning the filter.
