# Spec

## Question
When a learned policy meets conditions it was not trained on, do a calibrated failure alarm and a
safety filter reduce unsafe events, and what do they cost in task success and false stops?

## Why
Failure detectors for imitation policies already exist (FAIL-Detect, arXiv:2503.08558; SafeContract,
arXiv:2605.28726) and are mostly scored on detection quality. This project measures what happens to the
robot when the alarm and the filter are allowed to act. Check the literature again before claiming novelty.

## Task and policies
- Task: ALOHA cube transfer in MuJoCo (`AlohaTransferCube-v0`, 14 joints, one 480x640 camera, 400 steps).
- Data: `lerobot/aloha_sim_transfer_cube_human` v3.0 (50 episodes, 20,000 frames, MIT).
- Policies, in order: ACT, diffusion policy, then SmolVLA if time allows. LeRobot pinned to 0.7.1.

## Shifts
Cube friction, cube mass, camera pose, and action delay. Levels are fixed before the protected runs.

## Versions compared
| Version | Alarm | Filter |
|---|---|---|
| V0 | no | no |
| V1 | yes, stops and holds | no |
| V2 | no | yes |
| V3 | yes | yes |

- Alarm: a scalar score with a split-conformal threshold set on successful nominal rollouts only.
- Filter: first a CBF-QP on joint position, joint speed and workspace limits. A predictive filter built on
  `safefilter` comes second, because `safefilter` has only a vehicle model today and needs an arm model.

## Metrics
Task success, episodes with a safety violation, false-stop rate on episodes V0 would have finished,
alarm lead time, and added time per control step. Report counts with exact binomial intervals.
Versions run on identical seeds and are compared in pairs.

## Rules
- Separate seeds for training, calibration and test. No tuning on test seeds.
- Violation definitions and shift levels are written down before any protected run.
- Negative results are reported. No target number is written as if it were a result.
- Independent of any employer: no employer code, data, assets or machines without written permission.
