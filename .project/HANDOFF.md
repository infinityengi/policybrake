# Handoff (updated 2026-12-21, by Claude Code)

- **Objective:** M1, train ACT with 3 seeds and measure nominal success with intervals.
- **Current state:** M0 is done. The timing run finished on a Colab L4; numbers are in `docs/PLAN.md`.
- **Branch / HEAD / dirty:** main / see `git log -1` / clean. No GitHub remote yet; creating one needs Om's OK.
- **Verified facts:** 0.119 s per ACT step (100k steps = 3.3 h, about 9 units); 29.8 s per evaluation episode;
  balance 376.45 units. The 1,500-step test policy scored 0/10, as expected. That is not a result.
- **Done this session:** repo, spec, plan, timing and rehearsal scripts, tests, measured budget.
- **M1 job:** `just act-train SEED` works; the CPU rehearsal survived a forced VM loss (0.02 units).
- **Approved by Om (21 Dec):** three ACT runs, seeds 0-2, about 30 units in total. Nothing beyond that.
- **VM losses, 21 Dec:** seed 0 lost VM 1 in an internet outage (19:57-20:28, restart from 0) and VM 2 at 21:43
  (resumes from step 20,000). Cause not known (see RUNBOOK); the launcher now holds a live connection open.
  Limits: `--max-hours` 5.4 for seed 0, 3.9 for seeds 1 and 2, together at most 36 units.
- **Running (22:40, 21 Dec):** seed 1 on the only GPU Colab allows; a queue then runs seed 0 (resume) and seed 2.
  Logs: `.local/act/seedN.log`; exit codes in `.local/act/seedN.exit`.
- **EXACT next action:** see which of `results/act-seed{0,1,2}.json` exist. For a missing one, check `colab sessions`
  and `.local/act/seedN/`, then run `just act-train N` again; it attaches or resumes. Then pool the successes
  with exact binomial intervals and write them into `docs/PLAN.md`.
- **Commands to resume:** `just check`, `colab sessions`, `colab usage`
- **Don't repeat:** Colab's Python 3.13 cannot install `labmaze`; use the Python 3.12 environment in `act_timing.py`.
  A sourced ROS shell breaks pytest: `unset PYTHONPATH` first.
- **Don't touch:** the M1 protocol in `docs/SPEC.md` was fixed before the results.
