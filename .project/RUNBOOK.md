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

## Diffusion training (`just diffusion-train SEED`)
- The same launcher and job as ACT; settings are fixed in `docs/SPEC.md`. About 24 units and 9 h with evaluation (estimate).
  Rehearse first after any change: `just diffusion-rehearse --steps 40 --save-freq 10 --max-hours 1.5` (CPU).
- Limit: 9.5 h of VM time (about 26 units), plus 2 h (5.5 units) only if a finished policy may still have to be
  downloaded. The VM also gives itself back ten minutes after that if the laptop is gone.
- The launcher refuses to start if the result file exists. Rename the file to keep it.
- Full checkpoints are about 3.2 GB (estimate: policy 1.05 GB plus two optimizer copies), fetched while training goes
  on. One must arrive within the 95 min between saves, so the laptop needs at least 0.6 MB/s. The final one is
  about 1 GB, because it is saved without optimizer state. A run downloads about 14 GB: do not use a phone hotspot.
- A lost VM costs the steps since the last fetched checkpoint plus its upload: about 70 min of L4 time at 0.75 MB/s.
- Output: `.local/diffusion/seedN/`, `results/diffusion-seedN.json`.

## M2 pilot (`just pilot`)
- Definitions and rules: `docs/SPEC.md`. Simulator code: `scripts/colab/shift_sim.py`; test it with `just test-sim`
  after any change (`just check` skips those tests, because the simulator is not in the project environment).
- Rehearse first: `just pilot-rehearse` (CPU, ACT, 4 episodes on seeds 1000-1001, not the pilot seeds).
- Measured 26 Dec: 3.6 units, 1.0 VM hours, including a VM lost to a network outage before its first evaluation. Limit: 1.6 h of VM time plus 15 min, about 5 units.
- Each of the 10 evaluations is fetched when it finishes; the same command again does only the missing ones.
- Python runs a virtual environment's `.pth` files twice at startup: whatever they call must be safe to run twice.
- Never start Python without `MUJOCO_GL=egl` in an environment that holds the `policybrake_held.pth` patch: `glfw` starts a second Python
  to check itself, which loads the patch and starts another, without end. On 27 Dec this filled the laptop's memory and closed the app twice.
  Run local simulator tests in a clean `uv run --no-project` environment under `systemd-run --user -p MemoryMax=1500M`.
- Output: `results/m2-pilot.json` with a record per episode and the verdict of the two pilot rules; logs in `.local/pilot/seed0/`.

## M2 protected runs (`just protected`)
- The fixed protocol of `docs/SPEC.md` on seeds 3000-3049. Done 27 Dec 2026: 21.2 units, 7.82 VM hours, one VM.
- Limit: 9.5 h of VM time plus 15 min, about 27 units, all VMs together. It also stops at a balance of 90.
- After a stop, the same command does only the missing batches. Do not delete `.local/protected/seed0/`: it holds the finished ones.
- Output: `results/m2-protected.json`. Never rerun a finished batch because of its result.

## Arm filter, M3 (`just filter-check`, `just filter-rehearse`, `just filter-tune`)
- Design and rules: `docs/M3-FILTER.md`. Code: `scripts/colab/arm_filter.py`; test it with `just test-sim` after any change.
- `just filter-check DATASET_DIR`: 50 demonstrations with artificial jumps, on the laptop, about 1 minute. It must say `ready: yes`.
  Run it and `just test-sim` under `systemd-run --user --wait --pipe -p MemoryMax=1800M`.
- `just filter-rehearse`: Colab CPU, ACT, seeds 1000-1001, about 0.05 units (estimate). Do this before the first tuning run.
- `just filter-tune 0.9`: 120 episodes on seeds 2500-2519, 3.0 units measured, limit 1.6 h plus 15 min, about 5 units.
  Result `results/m3-tune-m90.json`; `keep` in its verdict is the rule of the design. It was true on 27 Dec 2026, so 80% is not run.
- `just filter-tune 0.9 --model-error 0.2`: the same with a wrong arm model, for the sensitivity check.
- `just filter-protected`: V2 on nominal and camera-severe, 200 episodes on M2's seeds, result `results/m3-protected-m90.json`.
  About 4.7 units and 1.7 h (estimate), limit 2.3 h plus 15 min, about 7 units. The launcher stops at a balance of 90, keeping the finished batches.
- Each setting has its own folder in `.local/`; the same command again does only the missing batches. Each run needs Om's OK.
- The job stops if the filter was asked for and an episode has no record of it.

## Demo videos (`just act-demo SEED`)
- Uploads `.local/act/seedN/policy` to a Colab CPU machine in 8 MB parts, runs 4 episodes on seeds 1000-1003
  and downloads the mp4s to `.local/demo/seedN/demo/`. The machine is released on exit.
- The Colab contents API does not create folders: the script makes them with `colab exec` first.

## Restore
- clone the kit → `~/workspace-kit/scripts/kit-install.sh` → clone this repo → `just setup` → `just check`
- `.local/` items worth keeping: `act/seed*/policy/` (trained policies, about 200 MB each)
