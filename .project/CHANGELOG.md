# Changelog

Newest first.

## 2026-12-28
- results: M3 filter-only runs, 200 protected episodes (`results/m3-protected-m90.json`): violations 14 against 80, table in the plan
- feat: `just filter-protected` runs the protected episodes with the arm filter (V2)
- docs: M3 covers two conditions, nominal and camera-severe, fixed in the spec before any protected M3 run

## 2026-12-27
- results: filter tuning, 0 of 120 episodes with an overspeed (`results/m3-tune-m90.json`); margin fixed at 90% in the spec
- feat: arm filter for M3 (one-step prediction of joint speed), `just filter-check` on the demonstrations, tuning runs with `just filter-tune`
- docs: the spec's CBF-QP is replaced by one-step prediction before any M3 run; design in `docs/M3-FILTER.md`
- results: M2 done, 900 protected episodes of the unprotected policies (`results/m2-protected.json`), table in the plan and README
- fix: the diffusion and ACT intervals in the plan's comparison were Wilson intervals from LeRobot labelled as exact; now exact
- feat: `just protected` runs the 900 protected M2 episodes in resumable batches of 10; only the pilot's policies are accepted

## 2026-12-26
- results: M2 pilot, 100 episodes on seeds 1500-1509 (`results/m2-pilot.json`); no shift level or definition changes
- fix: the shift patch installs once; Python runs a virtual environment's `.pth` files twice, which doubled steps and delays
- docs: M2 shift levels and safety-violation definitions fixed in the spec, based on replays of the demonstrations
- feat: shifted conditions and violation checks for the simulator (`just test-sim`), pilot job and launcher (`just pilot`)
- results: diffusion policy continued from step 40,000 and saved, 37/50 nominal successes (74.0%, exact 95% interval 59.7-85.4%)
- fix: the launcher replaces its notebook connection every 10 minutes, because one hung unnoticed after a network change
- results: diffusion policy seed 0, 39/50 nominal successes (78.0%, exact 95% interval 64.0-88.5%); the policy itself was lost
- fix: a second launcher for the same run refuses to start
- fix: downloads use 8 MB parts, fetch the scores first and look for newer files every 10 minutes; a VM that may hold
  a finished policy is kept 2 h longer; an existing result file is never overwritten
- docs: spec records that diffusion training continues from step 40,000 because the first policy was lost

## 2026-12-25
- docs: diffusion protocol for M2 fixed in the spec: one seed, batch 8, 100,000 steps
- feat: the resumable training job also trains the diffusion policy (`just diffusion-train SEED`)
- fix: the launcher holds a notebook connection during checkpoint uploads, resends hung commands, checks the time
  limit during long downloads, and the VM gives itself back if the laptop is gone

## 2026-12-24
- results: diffusion policy timed on an L4, 0.286 s per training step at batch 8, about 22 units per 100,000 steps
- results: held-transfer re-scoring of the M1 policies, 84/150 (56.0%, exact 95% interval 47.7-64.1%); 148 of 150 standard outcomes match M1
- feat: `just run` reports held transfer, compares it with M1 per episode and draws both in the figure
- fix: held runs save each batch, hold a notebook connection, resend the checksum step; the laptop watchdog ends with its run

## 2026-12-22
- docs: state the simulator's success rule, add held-transfer metric to the spec for M2, fix a wrong citation, add references
- docs: README with results figure, diagrams and demo; CI workflow; `just act-demo` for rollout videos
- results: M1 ACT baseline, 107/150 nominal successes (71.3%, exact 95% interval 63.4-78.4%)

## 2026-12-21
- feat: resumable ACT training job on Colab (`just act-train SEED`), rehearsed with a forced VM loss
- chore: project-os baseline v1.3.0
