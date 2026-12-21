# Handoff (updated 2026-12-21, by Claude Code)

- **Objective:** M1, train ACT with 3 seeds and measure nominal success with intervals.
- **Current state:** M0 is done. The timing run finished on a Colab L4; numbers are in `docs/PLAN.md`.
- **Branch / HEAD / dirty:** main / see `git log -1` / clean. No GitHub remote yet; creating one needs Om's OK.
- **Verified facts:** 0.119 s per ACT step (100k steps = 3.3 h, about 9 units); 29.8 s per evaluation episode;
  balance 376.45 units. The 1,500-step test policy scored 0/10, as expected. That is not a result.
- **Done this session:** repo, spec, plan, timing and rehearsal scripts, tests, measured budget.
- **M1 job:** `just act-train SEED` works; the CPU rehearsal survived a forced VM loss (0.02 units).
- **Approved by Om (21 Dec):** three ACT runs, seeds 0-2, about 30 units in total. Nothing beyond that.
- **Outage, 21 Dec 19:57-20:28:** seed 0 lost its first VM at about 18,000 steps, before a checkpoint, and restarted from 0
  (about 1 h, 2.7 units). Its limit is now 5.2 h; seeds 1 and 2 use `--max-hours 4.0`, so all three stay under 36 units.
- **EXACT next action:** see which of `results/act-seed{0,1,2}.json` exist. For a missing one, check `colab sessions`
  and `.local/act/seedN/`, then run `just act-train N` again; it attaches or resumes. Then pool the successes
  with exact binomial intervals and write them into `docs/PLAN.md`.
- **Commands to resume:** `just check`, `colab sessions`, `colab usage`
- **Don't repeat:** Colab's Python 3.13 cannot install `labmaze`; use the Python 3.12 environment in `act_timing.py`.
  A sourced ROS shell breaks pytest: `unset PYTHONPATH` first.
- **Don't touch:** the M1 protocol in `docs/SPEC.md` was fixed before the results.
