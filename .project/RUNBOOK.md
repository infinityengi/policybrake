# Runbook

`just --list` is the index of executable steps. This file holds what can't be scripted.
Machine-wide procedures: ~/workspace-kit/runbooks/ (link, don't copy).

## Prerequisites (last verified 2026-12-21)
- `uv`, `just`, `pre-commit`, and the signed-in `colab` command (`colab usage` shows the balance)

## Colab jobs
- `just colab-timing` asks for an L4, runs `scripts/colab/act_timing.py`, writes `results/act-timing.json` and stops the VM.
- Full output: `.local/colab/act-timing-*.log`.
- After any interrupted job, run `colab sessions`. If `pb-timing` is listed, run `colab stop -s pb-timing`,
  because an open session keeps spending units.

## Restore
- clone the kit → `~/workspace-kit/scripts/kit-install.sh` → clone this repo → `just setup` → `just check`
- `.local/` items worth keeping: none yet
