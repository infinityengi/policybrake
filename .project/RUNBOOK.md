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

## ACT training (`just act-train SEED`)
- About 10 units and 3.5-4 h per seed. Rehearse first after any change: `just act-rehearse` (CPU, almost free).
- The job runs detached on the VM. The laptop polls every 2 minutes and fetches each checkpoint (every 20,000 steps).
- Colab took back two L4 VMs (21 Dec) without a live notebook connection for 20-30 minutes. The cause is not known:
  two CPU VMs, with and without a busy notebook cell, both survived 45 minutes without any contact. GPU VMs may have
  other rules, or Colab may have needed the L4s. The launcher holds one connection open as a precaution.
- The held-transfer runs (22-24 Dec) had no held connection and lost four more VMs after 26-34 minutes; M1 runs with one
  lasted hours. `run_held.sh` holds one too since 24 Dec. Likely, not proven, that this is the cause.
- Colab gives this account one GPU VM at a time (error 412 for a second one, seen all evening on 21 Dec), so queued
  seeds run one after another. Each launcher retries every 5 minutes for 10 hours.
- Lost VM: the launcher gets a new one and continues by itself. Launcher killed: run the same command again.
- Limits per seed: 4.4 h of VM time, 8 VMs, 90 unit balance. The checkpoint is kept when a limit is hit.
- Output: `.local/act/seedN/` (`policy/`, `final/eval/`, `tail.txt`, `log.txt` after a failure), `results/act-seedN.json`.
- After an interrupted run, check `colab sessions` for `pb-act-sN`. An open session keeps spending units.

## Demo videos (`just act-demo SEED`)
- Uploads `.local/act/seedN/policy` to a Colab CPU machine in 8 MB parts, runs 4 episodes on seeds 1000-1003
  and downloads the mp4s to `.local/demo/seedN/demo/`. The machine is released on exit.
- The Colab contents API does not create folders: the script makes them with `colab exec` first.

## Restore
- clone the kit → `~/workspace-kit/scripts/kit-install.sh` → clone this repo → `just setup` → `just check`
- `.local/` items worth keeping: `act/seed*/policy/` (trained policies, about 200 MB each)
