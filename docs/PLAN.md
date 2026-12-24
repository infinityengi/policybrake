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
- Diffusion policy and SmolVLA are not timed yet. Time each one before its first full run.
- The alarm and the filter add time per step that is not in these numbers.
