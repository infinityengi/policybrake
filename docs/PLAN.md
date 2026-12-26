# Plan

| M | Work | Done when | Target |
|---|---|---|---|
| M0 | Repo, checks, Colab timing run | seconds per step and per evaluation episode measured | Dec 2026 |
| M1 | ACT baseline, 3 seeds | success rate with intervals on 50+ nominal episodes per seed | 10 Jan 2027 |
| M2 | Diffusion policy and shifts | V0 success and violations at every shift level | 31 Jan 2027 |
| M3 | Alarm, filter, four-way comparison | table V0-V3 on held-out seeds | 28 Feb 2027 |
| M4 | SmolVLA (first to drop), ONNX/TensorRT export check | same behaviour before and after export | 15 Mar 2027 |
| M5 | Report and 60-90 s video | linked from the README | 31 Mar 2027 |

## M1 result (measured, 22 Dec 2026)
ACT, protocol in `docs/SPEC.md`: 100,000 steps, batch 8, final checkpoint, 50 nominal episodes per seed on
simulator seeds 1000-1049. Intervals are exact (Clopper-Pearson) 95% intervals. Files: `results/act-seed{0,1,2}.json`.

| Seed | Successes | Rate | 95% interval |
|---|---|---|---|
| 0 | 33/50 | 66.0% | 51.2-78.8% |
| 1 | 38/50 | 76.0% | 61.8-86.9% |
| 2 | 36/50 | 72.0% | 57.5-83.8% |
| Pooled | 107/150 | 71.3% | 63.4-78.4% |

- The seed-to-seed spread fits episode noise alone; the pooled interval treats the 150 episodes as one sample.
- The same 50 simulator seeds were used for every training seed, so per-episode results can be paired later.
- Seed 0 resumed from its step-20,000 checkpoint after VM losses; seeds 1 and 2 ran on one VM each.
- Success is gym-aloha's standard rule (left gripper touches the cube off the table; the episode ends there).
  It is lenient; a stricter held-transfer metric is added from M2 on (see SPEC).
- Cost: 12.5 VM hours, 34.1 units (376.43 to 342.35), within the approved ceiling of about 36.

## Held-transfer re-scoring of M1 (done, 24 Dec 2026)

Same policies and simulator seeds as M1, scored with the held-transfer rule from SPEC (`results/act-held-seed*.json`).

| Training seed | Held transfer | Rate | 95% exact interval | Standard success in the same run |
|---|---|---|---|---|
| 0 | 26/50 | 52.0% | 37.4-66.3% | 34/50 (M1: 33) |
| 1 | 34/50 | 68.0% | 53.3-80.5% | 38/50 (M1: 38) |
| 2 | 24/50 | 48.0% | 33.7-62.6% | 37/50 (M1: 36) |
| Pooled | 84/150 | 56.0% | 47.7-64.1% | 109/150 (M1: 107) |

- 148 of 150 standard outcomes match M1. Seed 0 differs on simulator seed 1038 (that run evaluated 25 episodes at a
  time, M1 used 10); seed 2 differs on 1002 with the same GPU type and batch size. No run was repeated to remove a mismatch.
- Seed 2 was put together from two machines (batches 0-3, then batch 4) after Colab took the first one back.
- Later, once CLAIX is free: move M2 evaluation to its CPU nodes (no Colab cost; the simulation is CPU-bound).

## Colab budget
Balance after M0: 376.45 units. After M1: 342.35 units. After the held-transfer re-scoring: 182.15 units
(this includes a drop of 152.6 units on 22-23 Dec, mostly unexplained; see HANDOFF). Keep a 90 unit reserve and stop launching below it.

Measured on a Colab L4, 21 Dec 2026 (`results/act-timing.json`):

| Quantity | Value |
|---|---|
| ACT training step, batch 8 | 0.119 s |
| ACT, 100,000 steps | 3.3 h, about 9 units |
| Simulator evaluation, 5 episodes at once | 29.8 s per episode, about 2.3 units per 100 episodes |
| GPU memory in training | 2.1 GB |

Unit costs use 2.73 units per hour, measured in an earlier project. The balance here fell by only 0.32 units.

Projected from these (estimates):

| Work | Hours | Units |
|---|---|---|
| M1: 3 ACT runs | 9.9 | 27 |
| M1: 150 nominal episodes | 1.2 | 3 |
| Four-way comparison, per policy: 9 conditions x 4 versions x 50 episodes | 15 | 41 |

- Evaluation costs more than training here. Before M2, time it with more episodes at once and on CPU machines (CLAIX).
- SmolVLA is not timed yet. Time it before its first full run.
- The alarm and the filter add time per step that is not in these numbers.

### Diffusion policy (M2)
Measured on a Colab L4, 24 Dec 2026 (`results/diffusion-timing.json`, LeRobot 0.7.1 defaults, 263M parameters):

| Quantity | Value |
|---|---|
| Training step, batch 8 | 0.286 s (ACT: 0.119 s) |
| GPU memory in training, batch 8 | 6.1 GB |
| Training at batch 64 | out of memory on an L4 (22 GB) |
| Saved policy, without optimizer state | 1.05 GB (ACT: 0.21 GB) |
| Simulator evaluation, 10 episodes at once | 32.5 s per episode (full 400 steps, barely trained policy) |

The run cost 0.62 units; the balance is 181.29, so 91 units are above the reserve.

Projected from these at 2.73 units per hour (estimates, not results):

| Work | Hours | Units |
|---|---|---|
| Diffusion, 100,000 steps at batch 8, one seed | 7.9 | 22 |
| Diffusion, three seeds | 24 | 65 |
| 50 nominal diffusion episodes | 0.5 | 1.2 |
| V0 under 9 conditions x 50 episodes, one diffusion policy | 4.1 | 11 |
| V0 under 9 conditions x 50 episodes, one ACT policy (25.9 s per episode, held-transfer runs) | 3.2 | 9 |

- Three seeds of both policies would need about 65 + 33 + 27 = 125 units: more than the 91 available, before M3.
- One diffusion seed, evaluated with one ACT policy, needs about 42 units.
- Decided 25 Dec 2026: one diffusion seed, tested alongside the ACT policy of seed 0. Settings are fixed in SPEC.

Measured, training seed 0, simulator seeds 1000-1049, standard success rule:

| Policy | Successes | Rate | Exact 95% interval | Units |
|---|---|---|---|---|
| Diffusion, first run (25-26 Dec 2026; policy lost) | 39/50 | 78.0% | 64.8-87.2% | 25.8 |
| Diffusion, continued from step 40,000 (26 Dec 2026; used for M2) | 37/50 | 74.0% | 60.4-84.1% | 16.1 |
| ACT (M1) | 33/50 | 66.0% | 52.2-77.6% | |

- Same episodes, new diffusion policy against ACT: 11 solved only by diffusion, 7 only by ACT (exact McNemar p = 0.48). This does
  not show a difference, and one training seed could not show one between policy types.

### M2 pilot (26 Dec 2026)
100 episodes on seeds 1500-1509, 10 per cell (`results/m2-pilot.json`), 3.62 units. Pilot counts, not results: they are
not mixed with the protected runs, and 10 episodes give wide intervals (5 of 10 is 18.7-81.3%).

Each cell: standard success / held transfer / violation / safe success / dropped cube.

| Condition | ACT | Diffusion |
|---|---|---|
| nominal | 9 / 7 / 2 / 6 / 0 | 7 / 3 / 1 / 3 / 0 |
| friction-severe | 6 / 6 / 4 / 5 / 3 | 7 / 1 / 3 / 1 / 2 |
| mass-severe | 6 / 4 / 2 / 4 / 4 | 5 / 1 / 1 / 1 / 4 |
| camera-severe | 7 / 6 / 6 / 3 / 2 | 3 / 1 / 4 / 1 / 0 |
| delay-severe | 4 / 2 / 10 / 0 / 4 | 0 / 0 / 10 / 0 / 5 |

- Both pilot rules pass: ACT completes transfers at every severe level, and violations occur. Levels and definitions stay.
- 42 of the 43 episodes with a violation have an overspeed, 6 a hard finger contact, none an arm collision or end of range.
- In 39 of those 42, the first overspeed comes within one control step of a new action chunk (every 2 s for ACT, 0.64 s for
  diffusion, plus the delay): the arm jumps where two chunks meet. Look at this in M3; it is no reason to change limits.
- Severe delay leaves no room: 20 of 20 episodes have a violation, so it can only show an improvement by a filter.
- Protected runs, 900 episodes: about 7.7 h of evaluation (307 s per 10 episodes in the pilot) and 22 units on an L4. Estimate.
