# Handoff (updated 2026-12-21, by Claude Code)

- **Objective:** M0, measure what ACT training and simulator evaluation cost on a Colab L4.
- **Current state:** first launch got HTTP 503 (no L4 free, 0 units spent). The launcher now retries every 5 minutes, 24 tries.
- **Branch / HEAD / dirty:** main / see `git log -1` / see `git status`. No GitHub remote yet; creating one needs Om's OK.
- **Verified facts:** Colab balance was 376.78 units before the job. Log pattern checked against LeRobot 0.7.1 source.
- **Done this session:** project-os baseline, `docs/SPEC.md`, `docs/PLAN.md`, `scripts/colab/`, 7 tests.
- **Blocker:** none known.
- **EXACT next action:** read `results/act-timing.json`. If it is missing, read the tail of the newest `.local/colab/act-timing-*.log`.
  Then replace the budget estimates in `docs/PLAN.md` with the measured numbers.
- **Commands to resume:** `just check`, `colab sessions`, `colab usage`
- **Don't repeat:** do not install LeRobot or torch on the laptop.
- **Don't touch:** spending is approved for this timing run only, up to 5 units.
