# Plan

| M | Work | Done when | Target |
|---|---|---|---|
| M0 | Repo, checks, Colab timing run | seconds per step and per evaluation episode measured | Dec 2026 |
| M1 | ACT baseline, 3 seeds | success rate with intervals on 50+ nominal episodes per seed | 10 Jan 2027 |
| M2 | Diffusion policy and shifts | V0 success and violations at every shift level | 31 Jan 2027 |
| M3 | Alarm, filter, four-way comparison | table V0-V3 on held-out seeds | 28 Feb 2027 |
| M4 | SmolVLA (first to drop), ONNX/TensorRT export check | same behaviour before and after export | 15 Mar 2027 |
| M5 | Report and 60-90 s video | linked from the README | 31 Mar 2027 |

## Colab budget
Balance after M0: 376.45 units. Keep a 90 unit reserve and stop launching below it.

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
