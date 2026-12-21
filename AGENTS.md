# policybrake: agent instructions
<!-- kit:start agents-header -->
Kit: PROJECT_OS v1.3.0 (~/workspace-kit). Autonomy tiers: see kit section 2.
<!-- kit:end agents-header -->

## Purpose
TODO

## Layout
- `docs/`: spec and plan · `scripts/colab/`: GPU jobs · `results/`: small tracked result files
- `.project/`: status, handoff, decisions, changelog, runbook, tools, logs (tracked)
- `.local/`: caches, data, scratch (untracked)

## Commands
- setup: `just setup` · check everything: `just check` · tests: `just test` · run: `just run` · health: `just health`

## Conventions
- language versions, style, test location: TODO
- branches: work on `main` for small changes, `feat/<topic>` or a worktree for bigger ones
- commits: `<type>: summary`; the repo's git identity; no `Co-Authored-By` or AI trailers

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
- TODO
