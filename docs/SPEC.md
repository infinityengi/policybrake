# Spec

## Question
When a learned policy meets conditions it was not trained on, do a calibrated failure alarm and a
safety filter reduce unsafe events, and what do they cost in task success and false stops?

## Why
Failure detectors for imitation policies already exist (FAIL-Detect, Xu et al., RSS 2025, arXiv:2503.08558;
the SafeContract monitoring toolkit used by Gupta, arXiv:2605.28726) and are mostly scored on detection quality. This project measures what happens to the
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

## M1 baseline protocol (fixed on 21 Dec 2026, before any baseline result)
- ACT with LeRobot 0.7.1 defaults, batch 8, 100,000 steps, training seeds 0, 1 and 2.
- Only the final checkpoint is evaluated. No checkpoint is picked by its success rate.
- 50 nominal episodes per training seed, simulator seeds 1000-1049, the same for every policy.
- These simulator seeds are for the baseline only. Calibration uses 2000 and up, the protected test 3000 and up.

## M2 diffusion protocol (fixed on 25 Dec 2026, before any full diffusion run)
- Diffusion policy with LeRobot 0.7.1 defaults, batch 8, 100,000 steps, training seed 0 only.
- Batch 8 matches ACT and is the only size measured to fit: batch 64 ran out of memory on the L4. Equal steps
  do not mean equal compute: one diffusion step took 2.4 times as long as one ACT step.
- Only the final checkpoint is evaluated, on 50 nominal episodes, simulator seeds 1000-1049, scored as in M1.
- It is compared with the ACT policy of training seed 0, chosen for the matching seed and not for its success.
- One training seed cannot show how much results vary between training runs. Reports must say so and must not
  claim that one policy type is better in general.
- If training fails, it continues from the last checkpoint. A finished run is not repeated because of its result.
- Deviation, 26 Dec 2026: the first run finished (39/50), but its policy was lost before it was downloaded.
  Training continues from its checkpoint of step 40,000, which gives a different final policy. Both scores are
  reported, and the new policy is used for M2 whichever score is higher. Decided before the new run started.

## Metrics
Success definitions (added 22 Dec 2026, before any M2 run; M1 used the standard rule only):
- Standard: gym-aloha reward 4 at any step, i.e. the left gripper touches the cube while the cube is off the
  table. The environment ends the episode there. Reported for comparability with published numbers.
- Held transfer: the left gripper touches the cube, the right gripper does not, and the cube is off the table,
  for 50 consecutive steps (1 s). Needs episodes that continue past the first reward-4 step.

Task success, episodes with a safety violation, false-stop rate on episodes V0 would have finished,
alarm lead time, and added time per control step. Report counts with exact binomial intervals.
Versions run on identical seeds and are compared in pairs.

## Rules
- Separate seeds for training, calibration and test. No tuning on test seeds.
- Violation definitions and shift levels are written down before any protected run.
- Negative results are reported. No target number is written as if it were a result.
- Independent of any employer: no employer code, data, assets or machines without written permission.
