# Handoff (updated 2026-12-21, by Claude Code)

- **Objective:** M1, train ACT with 3 seeds and measure nominal success with intervals.
- **Current state:** M0 is done. The timing run finished on a Colab L4; numbers are in `docs/PLAN.md`.
- **Branch / HEAD / dirty:** main / see `git log -1` / clean. No GitHub remote yet; creating one needs Om's OK.
- **Verified facts:** 0.119 s per ACT step (100k steps = 3.3 h, about 9 units); 29.8 s per evaluation episode;
  balance 376.45 units. The 1,500-step test policy scored 0/10, as expected. That is not a result.
- **Done this session:** repo, spec, plan, timing and rehearsal scripts, tests, measured budget.
- **Blocker:** none. An L4 can take an hour or more to get (HTTP 503).
- **EXACT next action:** write the M1 training job. It must download checkpoints during the run, because the current
  script deletes them with the VM. Rehearse it on CPU, then ask Om before spending about 30 units.
- **Commands to resume:** `just check`, `just colab-rehearse`, `colab sessions`, `colab usage`
- **Don't repeat:** Colab's Python 3.13 cannot install `labmaze`; use the Python 3.12 environment in `act_timing.py`.
- **Don't touch:** no spending is approved beyond the finished timing run.
