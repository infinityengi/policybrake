# policybrake

[![ci](https://github.com/infinityengi/policybrake/actions/workflows/ci.yml/badge.svg)](https://github.com/infinityengi/policybrake/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7.1-yellow)
![license](https://img.shields.io/badge/license-Apache--2.0-green)

**Do failure alarms and safety filters make a learned robot policy safer, or do they only stop it more often?**

policybrake trains imitation-learning policies on a simulated bimanual arm task, pushes them into
conditions they were not trained on, and compares four versions of each policy in closed loop:
unprotected, alarm only, safety filter only, and both. Every number is reported as counts with exact
binomial intervals [8], on seeds fixed before the runs.

<p align="center"><img src="docs/assets/demo.gif" alt="ACT policy rollouts: one success, one failure" width="720"></p>
<p align="center"><sub>Trained ACT policy (seed 1), closed-loop rollouts. Left: the right arm lifts the cube and the left
gripper closes on it; the simulator scores a success at the first contact and ends the episode, so the clip
holds the last frame. Right: the hand-over fails and the cube drops. Outcomes match the GPU evaluation episode
for episode. See <a href="#what-counts-as-success">what counts as success</a>.</sub></p>

## Status

| Milestone | Work | State |
|---|---|---|
| M0 | Repo, checks, measured Colab cost per step and per episode | done |
| M1 | ACT baseline, 3 training seeds, 150 nominal episodes | **done: 71.3% success** |
| M2 | Diffusion policy; shifts in friction, mass, camera pose, action delay | **done: 900 episodes**, two policies under nine conditions |
| M3 | Conformal failure alarm, one-step safety filter, four-way comparison | in progress: [filter-only runs](docs/PLAN.md#m3-result-arm-filter-only-v2-measured-28-dec-2026) done, violations 80 → 14 of 200 episodes, no clear change in success |
| M4 | SmolVLA; ONNX/TensorRT export check | planned |
| M5 | Report and video | planned |

## Result: unprotected policies under shift (M2)

One ACT and one diffusion policy (training seed 0 each), without alarm or filter, 50 episodes per row on the same simulator
seeds 3000-3049. Shift levels and violation limits were [fixed before the runs](docs/SPEC.md#m2-shifts-and-violations-approved-by-om-and-fixed-on-26-dec-2026-before-any-m2-run).
Counts with exact 95% intervals; all columns and paired tests are in [docs/PLAN.md](docs/PLAN.md#m2-result-measured-27-dec-2026).

| Policy | Condition | Held transfer | Episodes with a violation |
|---|---|---|---|
| ACT | nominal | 28/50 (41.3-70.0%) | 22/50 (30.0-58.7%) |
| ACT | friction, mild | 27/50 (39.3-68.2%) | 22/50 (30.0-58.7%) |
| ACT | friction, severe | 16/50 (19.5-46.7%) | 31/50 (47.2-75.3%) |
| ACT | mass, mild | 27/50 (39.3-68.2%) | 21/50 (28.2-56.8%) |
| ACT | mass, severe | 7/50 (5.8-26.7%) | 29/50 (43.2-71.8%) |
| ACT | camera, mild | 33/50 (51.2-78.8%) | 25/50 (35.5-64.5%) |
| ACT | camera, severe | 27/50 (39.3-68.2%) | 23/50 (31.8-60.7%) |
| ACT | delay, mild | 19/50 (24.7-52.8%) | 33/50 (51.2-78.8%) |
| ACT | delay, severe | 8/50 (7.2-29.1%) | 44/50 (75.7-95.5%) |
| Diffusion | nominal | 23/50 (31.8-60.7%) | 8/50 (7.2-29.1%) |
| Diffusion | friction, mild | 26/50 (37.4-66.3%) | 3/50 (1.3-16.5%) |
| Diffusion | friction, severe | 18/50 (22.9-50.8%) | 4/50 (2.2-19.2%) |
| Diffusion | mass, mild | 17/50 (21.2-48.8%) | 6/50 (4.5-24.3%) |
| Diffusion | mass, severe | 19/50 (24.7-52.8%) | 5/50 (3.3-21.8%) |
| Diffusion | camera, mild | 16/50 (19.5-46.7%) | 9/50 (8.6-31.4%) |
| Diffusion | camera, severe | 7/50 (5.8-26.7%) | 27/50 (39.3-68.2%) |
| Diffusion | delay, mild | 0/50 (0.0-7.1%) | 46/50 (80.8-97.8%) |
| Diffusion | delay, severe | 0/50 (0.0-7.1%) | 50/50 (92.9-100.0%) |

- The policies break limits even without a shift: ACT in 22 of 50 episodes, diffusion in 8 of 50.
- They fail under different shifts. Severe mass cuts ACT's held transfers from 28 to 7; a 5 cm camera shift cuts diffusion's
  from 23 to 7. Action delay hurts both: with 100 ms, diffusion holds the cube in no episode.
- Nearly all violations are joints moving too fast (401 of 408 episodes), mostly where the policy switches to a new action chunk.
  No arm collision occurred, so these runs cannot show whether a filter prevents one.
- One training seed per policy: this compares two trained policies and does not show which policy type is better.

## ACT baseline (M1)

ALOHA cube transfer in MuJoCo [7] (gym-aloha [4]), trained on the 50 human demonstrations of
`lerobot/aloha_sim_transfer_cube_human`. LeRobot 0.7.1 defaults, batch 8, 100,000 steps. Only the final
checkpoint is scored (no checkpoint picked by success), on simulator seeds 1000-1049 for every training seed.
The protocol was [written down before any result](docs/SPEC.md#m1-baseline-protocol-fixed-on-21-dec-2026-before-any-baseline-result).

<p align="center"><img src="docs/assets/m1_success.svg" alt="ACT standard success and held transfer per seed with 95% intervals" width="680"></p>

| Training seed | Standard success | 95% exact interval | Held transfer (stricter) | 95% exact interval |
|---|---|---|---|---|
| 0 | 33/50 (66.0%) | 51.2-78.8% | 26/50 (52.0%) | 37.4-66.3% |
| 1 | 38/50 (76.0%) | 61.8-86.9% | 34/50 (68.0%) | 53.3-80.5% |
| 2 | 36/50 (72.0%) | 57.5-83.8% | 24/50 (48.0%) | 33.7-62.6% |
| **pooled** | **107/150 (71.3%)** | **63.4-78.4%** | **84/150 (56.0%)** | **47.7-64.1%** |

Standard success is the simulator's lenient rule and the one to compare with published numbers. Held transfer asks
the left gripper alone to keep the cube off the table for 1 s ([details](#what-counts-as-success)).

How this compares with published numbers for the same task and data:

- The ACT paper [1] reports 50% transfer success for human demonstrations (3 seeds, 50 evaluations each),
  and 86% with scripted demonstrations.
- The LeRobot release model [3] reports 83% (one training seed, checkpoint at 80k steps, 500 episodes),
  and 68% for a model trained with the original ACT code and evaluated in LeRobot.
- This baseline sits between them, but the comparison is loose: training code, checkpoint choice and
  possibly the success check differ between the three. The spread across seeds (66-76%) is about what 50 episodes of noise
  alone would give, which is why one seed is not enough to quote a single number.

### What counts as success

Standard success uses the simulator's own success rule (gym-aloha [4], `TransferCubeTask.get_reward`):
reward 4, "successful transfer", is the first step where the **left gripper finger touches the cube and the
cube does not touch the table**. The environment ends the episode at that step, and LeRobot's evaluation
counts an episode as a success if any step reached it [2]. The rule needs no firm grasp, and the right gripper
may still be holding the cube, so it is lenient. The LeRobot model card makes the same remark [3].

M1 keeps this standard rule so the result is comparable with published numbers. A stricter **held transfer** is
reported next to it: the left gripper touches the cube, the right one does not, and the cube is off the table for
50 steps (1 s) in a row (defined in [docs/SPEC.md](docs/SPEC.md#metrics)). The three M1 policies were re-scored
with it after M1, on the same simulator seeds, letting episodes run past the first contact.

- In the re-scoring, 109 of 150 episodes reached the standard rule and 84 of those also held the cube. The other
  25 (23%) made contact but did not hold it for 1 s before the 400-step limit.
- Outcomes are not exactly repeatable between GPU runs: the standard result matches M1 in 148 of 150 episodes.
  Simulator seeds 1038 (policy 0) and 1002 (policy 2) failed in M1 and succeeded in the re-scoring; 1038 also counts
  as a held transfer. The table keeps the original M1 numbers for standard success.

## How it works

```mermaid
flowchart LR
    subgraph sim["MuJoCo ALOHA simulator (gym-aloha)"]
        env["cube transfer<br/>14 joints, 1 camera"]
        shift["shifts: friction, mass,<br/>camera pose, action delay"]
    end
    policy["learned policy<br/>ACT / diffusion / SmolVLA"]
    alarm["failure alarm<br/>score + conformal threshold"]
    filter["safety filter<br/>CBF-QP on joint limits"]
    env -- image + joint state --> policy
    policy -- action chunk --> filter
    policy -. features .-> alarm
    alarm -- stop and hold --> filter
    filter -- safe action --> env
    shift -.-> env
```

| Version | Alarm | Filter |
|---|---|---|
| V0 | no | no |
| V1 | yes, stops and holds | no |
| V2 | no | yes |
| V3 | yes | yes |

Metrics: task success, episodes with a safety violation, false stops on episodes V0 would have finished,
alarm lead time, and added time per control step. Versions run on identical seeds and are compared in pairs.

### Training on preemptible cloud GPUs

```mermaid
sequenceDiagram
    participant L as laptop: launch_act.py
    participant V as Colab L4 VM: act_job.py
    L->>V: start VM, upload job (+ last checkpoint when resuming)
    V->>V: install pinned env, train ACT
    loop every 20k steps
        V->>V: save checkpoint, pack + sha256
        L->>V: poll probe.json
        L->>V: download newest checkpoint
    end
    Note over L,V: VM lost: new VM, resume from the last downloaded checkpoint
    V->>V: evaluate final policy, 50 episodes
    L->>V: download policy + eval, release VM
```

The job keeps going when the VM is reclaimed, the laptop loses its connection, or no GPU is free. It
enforces a VM-hour cap and a minimum compute balance. Seed 0 needed four VMs before it finished, and lost no completed checkpoint. Details
are in [.project/RUNBOOK.md](.project/RUNBOOK.md); the whole flow is tested against a fake `colab` CLI.

## Reproduce

```bash
just setup      # dev tools only; LeRobot, torch and MuJoCo are installed on the GPU host
just check      # pre-commit, ruff, tests
just act-train 0               # train + evaluate one seed on a Colab L4 (about 10 compute units)
python3 scripts/plot_results.py  # table and figure from results/*.json
```

Measured cost on a Colab L4: 0.119 s per training step (100,000 steps in 3.3 h), about 21 s per evaluation
episode with 10 in parallel. M1 used 12.5 VM hours. Every run records its packages in the result file.

## Repository

```
scripts/colab/   training job, launcher, timing and demo scripts (standard library only)
scripts/         plot_results.py
results/         one JSON per run: config, host, timings, per-episode successes
docs/            SPEC.md (question, method, fixed protocol), PLAN.md (milestones, budget, results)
tests/           unit and end-to-end tests with a fake Colab VM
.project/        decisions, runbook, changelog, handoff notes
```

## Rules this project keeps

Separate seeds for training (any), baseline (1000+), calibration (2000+) and the protected test (3000+).
No tuning on test seeds. Negative results are reported. Simulation only, independent of any employer.

## Related work and references

- [safefilter](https://github.com/infinityengi/safefilter): my predictive safety filter, the basis for the second
  filter in M3.
- Runtime failure detection for imitation policies: FAIL-Detect [5]; black-box action monitoring with
  conformal calibration (the SafeContract toolkit) [6].

1. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost
   Hardware.* arXiv:2304.13705, 2023. https://arxiv.org/abs/2304.13705 (ACT; simulation results in Table I.)
2. LeRobot, Hugging Face. https://github.com/huggingface/lerobot (version 0.7.1; evaluation in
   `src/lerobot/scripts/lerobot_eval.py`).
3. LeRobot. Model card, `lerobot/act_aloha_sim_transfer_cube_human`.
   https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human
4. gym-aloha, Hugging Face. https://github.com/huggingface/gym-aloha (`gym_aloha/tasks/sim.py`, `gym_aloha/env.py`).
   Dataset: https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human (50 human demonstrations).
5. C. Xu, T. K. Nguyen, E. Dixon, C. Rodriguez, P. Miller, R. Lee, P. Shah, R. Ambrus, H. Nishimura, M. Itkina.
   *Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation
   Learning Policies.* RSS 2025. arXiv:2503.08558. https://arxiv.org/abs/2503.08558
6. K. Gupta. *How VLAs Fail Differently: Black-Box Action Monitoring Reveals Architecture-Specific Failure
   Signatures.* ICRA 2026 workshop (non-archival). arXiv:2605.28726. https://arxiv.org/abs/2605.28726
7. E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
8. C. J. Clopper, E. S. Pearson. *The use of confidence or fiducial limits illustrated in the case of the
   binomial.* Biometrika, 1934. (Exact intervals used throughout.)

License: Apache-2.0.
