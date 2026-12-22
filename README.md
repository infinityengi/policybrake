# policybrake

[![ci](https://github.com/infinityengi/policybrake/actions/workflows/ci.yml/badge.svg)](https://github.com/infinityengi/policybrake/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7.1-yellow)
![license](https://img.shields.io/badge/license-Apache--2.0-green)

**Do failure alarms and safety filters make a learned robot policy safer, or do they only stop it more often?**

policybrake trains imitation-learning policies on a simulated bimanual arm task, pushes them into
conditions they were not trained on, and compares four versions of each policy in closed loop:
unprotected, alarm only, safety filter only, and both. Every number is reported as counts with exact
binomial intervals, on seeds fixed before the runs.

<p align="center"><img src="docs/assets/demo.gif" alt="ACT policy rollouts: one success, one failure" width="720"></p>
<p align="center"><sub>Trained ACT policy (seed 1), real closed-loop rollouts. Left: the cube is handed over.
Right: the hand-over fails and the cube drops. Failures like this one are what the alarm and filter target.
Outcomes match the GPU evaluation episode for episode.</sub></p>

## Status

| Milestone | Work | State |
|---|---|---|
| M0 | Repo, checks, measured Colab cost per step and per episode | done |
| M1 | ACT baseline, 3 training seeds, 150 nominal episodes | **done: 71.3% success** |
| M2 | Diffusion policy; shifts in friction, mass, camera pose, action delay | next |
| M3 | Conformal failure alarm, CBF safety filter, four-way comparison | planned |
| M4 | SmolVLA; ONNX/TensorRT export check | planned |
| M5 | Report and video | planned |

## Result so far: ACT baseline (M1)

ALOHA cube transfer in MuJoCo, trained on the 50 human demonstrations of
`lerobot/aloha_sim_transfer_cube_human`. LeRobot 0.7.1 defaults, batch 8, 100,000 steps. Only the final
checkpoint is scored (no checkpoint picked by success), on simulator seeds 1000-1049 for every training seed.
The protocol was [written down before any result](docs/SPEC.md#m1-baseline-protocol-fixed-on-21-dec-2026-before-any-baseline-result).

<p align="center"><img src="docs/assets/m1_success.svg" alt="ACT success per seed with 95% intervals" width="680"></p>

| Training seed | Successes | Rate | 95% exact interval |
|---|---|---|---|
| 0 | 33/50 | 66.0% | 51.2-78.8% |
| 1 | 38/50 | 76.0% | 61.8-86.9% |
| 2 | 36/50 | 72.0% | 57.5-83.8% |
| **pooled** | **107/150** | **71.3%** | **63.4-78.4%** |

How this compares with published numbers for the same task and data:

- The [ACT paper](https://arxiv.org/abs/2304.13705) reports 50% for human demonstrations.
- The [LeRobot release model](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) reports 83%
  (one training seed, checkpoint at 80k steps, 500 episodes), and 68% for a model from the original ACT code.
- This baseline sits between them. The spread across seeds (66-76%) is about what 50 episodes of noise
  alone would give, which is why one seed is not enough to quote a single number.

## How it works

```mermaid
flowchart LR
    subgraph sim["MuJoCo ALOHA simulator"]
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

## Related

- [safefilter](https://github.com/infinityengi/safefilter): predictive safety filter, the basis for the second filter in M3.
- Failure detection for imitation policies: FAIL-Detect (arXiv:2503.08558), SafeContract (arXiv:2605.28726).

License: Apache-2.0.
