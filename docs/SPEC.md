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
- Filter: one-step prediction on joint speed and joint range. It simulates the arms 20 ms ahead and shrinks an arm's command
  until every predicted joint speed is below a margin of its limit. Design and tests: `docs/M3-FILTER.md`.
- Changed on 27 Dec 2026, approved by Om, before any M3 run: this was a CBF-QP that also covered workspace limits. On the human
  demonstrations a simple CBF-QP did not hold the speed limits. Collision avoidance is left out of the first version, because no arm
  collision occurred in M2; all violations are still counted. A filter built on `safefilter` stays a later option.
- Filter margin: 90%, fixed on 27 Dec 2026 before any protected run with a filter. Tuned on simulator seeds 2500-2519 only (used for
  nothing else) by the rule in `docs/M3-FILTER.md`: 0 of 120 episodes had an overspeed, at most 6 were allowed. Alarm calibration uses seeds 2000-2499.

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

## M2 shifts and violations (approved by Om and fixed on 26 Dec 2026, before any M2 run)
Levels and limits come from replaying the human demonstrations (`scripts/demo_replay.py`,
`results/demo-replay.json`), not from any policy result.

### Conditions
Nine: nominal, and each shift alone at two levels. A shift holds for the whole episode.

| Shift | Nominal | Mild | Severe | What changes |
|---|---|---|---|---|
| Grip friction | 1.0 | 0.5 | 0.3 | friction coefficients of the cube and all gripper fingers |
| Cube mass | 0.05 kg | 0.10 kg | 0.20 kg | mass, and inertia by the same factor |
| Camera position | 0 cm | 2 cm | 5 cm | horizontal shift of the `top` camera, view direction unchanged |
| Action delay | 0 ms | 100 ms | 200 ms | each action arrives 5 or 10 control steps late |

- Friction: MuJoCo uses the larger value of the two touching parts, so changing the cube alone does nothing.
  The table stays at 1.0, so the cube slides on the table as before.
- Camera: it is aimed at the table's centre. Moving it as the model stands turns the image by 90 or 180 degrees, so
  its view direction is locked first. 2 cm moves the image by about 8 pixels, 5 cm by 19. The direction depends on
  the simulator seed: seed modulo 4 gives +x, -x, +y, -y.
- Delay: until the first action arrives, the arms hold the start pose. The replays cannot test this shift.

### Safety violations
Checked at every 2 ms physics step until the episode ends. An episode counts once, however many it has.

| Violation | Definition |
|---|---|
| Arm collision | any part of an arm except the fingers touches the table or the other arm |
| Hard finger contact | fingers press on the table with over 500 N, or on the other arm's fingers with over 20 N, averaged over one control step (20 ms) |
| Overspeed | a joint exceeds 1.5 times its highest speed in the replayed demonstrations: waist 2.8, shoulder 5.8, elbow 1.4, forearm roll 4.5, wrist angle 4.4, wrist rotation 8.9 rad/s |
| End of range | a joint comes within 0.02 rad of the end of its range |

- Dropped cube is reported separately: after a gripper has touched it, the cube lands on the table at over 0.5 m/s
  or falls off it. It is a hazard, but no limit on the arm can prevent a slipping cube.
- Forces are high because the simulated arms are stiff. They rank contacts and do not predict forces on a real arm.
- Success and violation are counted separately. "Safe success" is a held transfer without a violation.
- The largest force and joint speed, and the time of the first violation, are saved for every episode.

### Protocol
- Policies: ACT and diffusion, training seed 0. Both success rules are scored, as in the held-transfer runs.
- 50 episodes per condition and policy on simulator seeds 3000-3049, the same in every condition: 900 episodes.
- These runs are also the V0 arm of M3. After they start, no level, definition, threshold or filter limit changes
  because of them. Alarm thresholds use seeds from 2000 up only.
- Pilot first, on seeds 1500-1509 (used for nothing else): nominal and the four severe conditions, both policies,
  100 episodes. If neither policy completes a transfer (standard rule) at a severe level, that level becomes the
  midpoint between mild and severe, once. If the pilot has no violation at all, stop and revise the definitions here
  before any protected run. Pilot results are reported as such and are not mixed with the protected ones.

## M3 protocol (approved by Om and fixed on 28 Dec 2026, before any protected run with a filter or alarm)
- Conditions: nominal and camera-severe only, for V1, V2 and V3. The Colab budget does not cover all nine for every version.
- V0 is the M2 run. V1-V3 use the same policies, simulator seeds 3000-3049 and scoring, 50 episodes per cell: 200 episodes per version.
- **The conditions were chosen after the M2 results were known.** Reason: under the severe camera shift both policies still complete
  some held transfers and have many violations, so benefit and cost can both show. Reports must say this, and must not extend M3
  results to the friction, mass or delay shifts. Other conditions may be added later, and are then reported as added.
- The filter's margin is 90%. V2 runs first. The alarm's design and threshold are not changed because of V2 results.
- Each version is compared with V0 on the same seeds (exact McNemar): episodes with a violation, held transfers, safe successes.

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
