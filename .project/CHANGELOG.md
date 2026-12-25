# Changelog

Newest first.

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
