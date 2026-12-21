# policybrake: agent instructions
<!-- kit:start agents-header -->
Kit: PROJECT_OS v1.3.0 (~/workspace-kit). Autonomy tiers: see kit section 2.
<!-- kit:end agents-header -->

## Purpose
Measure whether failure alarms and safety filters make learned robot-arm policies safer in closed loop.
Simulation only. Question, versions and metrics: `docs/SPEC.md`; milestones and Colab budget: `docs/PLAN.md`.

## Layout
- `docs/`: spec and plan · `scripts/colab/`: GPU jobs · `results/`: small tracked result files
- `.project/`: status, handoff, decisions, changelog, runbook, tools, logs (tracked)
- `.local/`: caches, data, scratch (untracked)

## Commands
- setup: `just setup` · check everything: `just check` · tests: `just test` · run: `just run` · health: `just health`

## Conventions
- language versions, style, test location: Python 3.12+, `uv`, ruff (line length 110), tests in `tests/`; LeRobot and torch run on the GPU host only
- branches: work on `main` for small changes, `feat/<topic>` or a worktree for bigger ones
- commits: `<type>: summary`; the repo's git identity; no `Co-Authored-By` or AI trailers

## Handoff and token use
- Update `.project/HANDOFF.md` about every 200k tokens (estimate if no exact count is shown) and at each milestone.
- Read only the parts of files and logs you need: search first, then read ranges or the tail.

<!-- kit:start agents-workflow -->
## Workflow
1. Start: read .project/HANDOFF.md and .project/STATUS.md; check git state.
2. Work in bounded steps; run `just check` before declaring done.
3. End of a meaningful session: update HANDOFF.md, append an event to .project/logs/events.jsonl,
   update CHANGELOG/DECISIONS if warranted.
4. Annoyed by something? Add one line to ~/workspace-kit/evolution/FRICTION.md.
5. Never put secrets, employer material or company links in this repo.
<!-- kit:end agents-workflow -->

## Don'ts (project-specific)
- Never launch a Colab job below a 90 unit balance, and state the expected cost first.
- Never tune thresholds, shifts or filter limits on test seeds.
- Never write a target or an estimate as a measured result.
- No employer code, data, assets or machines without written permission.
- No large installs on the laptop (4 GB GPU, disk nearly full).
