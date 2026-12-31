# Handoff (updated 2026-12-28, by Claude Code)

## Now: M3 filter-only runs (V2) done on branch `feat/m3-protected`; next is the alarm

> **28 Dec 22:57, V2 done: 200 episodes, one L4, 1.79 h, 4.8 units, balance 105.70, no sessions.** `results/m3-protected-m90.json`, table in PLAN.
> - Violations 14 against 80 of 200 without the filter, overspeed 1 against 79, hard contacts 13 against 12, held 80 against 85.
> - Checked: 4 cells of 50 on seeds 3000-3049, filter settings in every record, totals match a recount, policies and packages as in M2.
> - Pairs contain rerun noise: untouched episodes are often not identical to V0 (likely GPU differences between runs, see PLAN).
> - Next: design the alarm (V1, V3), calibrate on seeds 2000-2499. Do not change its design because of V2. 15.7 units are free.

> **27 Dec 22:06, tuning run done: 120 episodes on seeds 2500-2519, 1.13 h, 3.0 units, balance 110.48, no sessions.** `results/m3-tune-m90.json`,
> table in `docs/M3-FILTER.md`. 0 of 120 have an overspeed (at most 6 allowed), so 90% is fixed in SPEC; do not run 80%.
> - Checked: 6 cells of 20, filter settings in every record, totals match a recount, policies and packages identical to M2's.
> - The 9 violations are hard finger contacts, 6 of them diffusion with the severe camera shift. No unfiltered runs on these seeds.
> - The rehearsal before it passed (0.3 h).
> - 28 Dec: `just filter-protected` is built on `feat/m3-protected` (done, see above). Filter PR: infinityengi/policybrake#1, CI green.
> - Om fixed M3 to nominal and camera-severe (SPEC, M3 protocol). Optional: wrong-model check, `just filter-tune 0.9 --model-error 0.2`
>   (3 units, needs Om's OK).

> **27 Dec 08:55, protected runs done: 900 episodes, one VM, 7.82 h, 21.2 units, balance 113.5, no sessions.** `results/m2-protected.json`,
> tables and paired tests in PLAN, short version in README. Checked: 18 cells of 50 on seeds 3000-3049, stored totals match a recount,
> policies and packages identical to the pilot's. These runs are the V0 arm of M3: do not change definitions, levels or limits because of them.
> - The rehearsal before it passed (0.27 h). Several connection drops during the run cost nothing.
> - Next: M3. Decide first where it runs: V1-V3 on all cells need about 64 units (estimate), 20.5 are available above the reserve.
> - Filter target: 401 of 408 violating episodes have an overspeed, 345 of these first at a switch to a new action chunk. No arm collisions.
> - LeRobot's `pc_success_ci95` is a Wilson interval. Use `clopper_pearson` in `scripts/plot_results.py` for reports.

> **26 Dec 23:30, pilot done: 100 episodes, 3.62 units, balance 134.69, no sessions.** `results/m2-pilot.json`, table in PLAN.
> - Verdict: every severe level was completed by at least one policy and there are violations, so SPEC stays as it is.
> - The first rehearsal failed: Python runs `.pth` files twice in a virtual environment, so the patch was installed twice
>   (steps and delays doubled). Fixed with a test in `just test-sim`; the second rehearsal agreed with LeRobot.
> - Pushed as 96b473a, CI green.
> - **Protected mode built (27 Dec), not yet run on Colab:** `just protected`. Seeds 3000-3049, 9 conditions, both
>   policies, 90 batches of 10; each batch is fetched when done, the same command again does only the missing ones. It refuses
>   other settings and policies that differ from the pilot's. Output `results/m2-protected.json`. Tested with the fake Colab only.
> - Next, each needs Om's OK: `just pilot-rehearse` (now also joins batches, about 0.05 units), then `just protected`
>   (about 22 units and 8 h; limit 9.75 h of VM time, about 27 units). Estimates.

> **26 Dec 18:00, diffusion policy of seed 0 trained and saved: 37/50 (74.0%, 59.7-85.4%).** Continued from step 40,000, one VM, 5.9 h,
> 16.1 units, balance 138.35, no sessions. The first run had 39/50; both are reported, this policy is used for M2 (SPEC).
> - Policy: `.local/diffusion/seed0/policy` (1.05 GB, the only copy; `model.safetensors` sha256 starts 141a4258e811c3ac).
>   Results: `results/diffusion-seed0.json`, `results/diffusion-seed0-run1.json`, comparison in PLAN.
> - Next: fix shift levels and violation definitions in SPEC before any protected run, then time the evaluation on CLAIX CPU nodes.
> - Launcher: replaces its connection every 10 minutes (tested with the fake CLI only, not yet on Colab).
> - VPN: use the RWTH Split Tunnel, so that Colab traffic does not go through it.
> - Optional: checkpoint backup to the private Hugging Face repo `oprksahu/policybrake-checkpoints` (empty). A VM would need a token
>   limited to that repo; Om has no time for it now. Never put the account-wide token on a Colab machine.
>
> **26 Dec 07:10, diffusion run finished on the VM (39/50) but the trained policy is lost. Needs Om's OK to train again from
> step 40,000.** Trained 100,000 steps, evaluated 39/50 (78.0%, 64.0-88.5%) by 05:57; ACT seed 0 had 33/50.
> - Cause: the internet line went bad at about 02:50 (2 s latency, 0.01 MB/s at 07:09, router fine, laptop idle). The launcher
>   could not fetch the 1 GB policy and released the VM at its 9.5 h limit. Cost 25.8 units, balance 154.48, 0 assignments.
> - Saved: the full checkpoint of step 40,000 (checksums verified, `.local/diffusion/seed0/packs/`), the score and 39 of 50
>   outcomes (`results/diffusion-seed0-run1.json`), the run's logs (`.local/diffusion/seed0-run1/`). ckpt-0060000 is incomplete, useless.
> - Before another run, fix the launcher: small parts (48 MB parts timed out with no progress), fetch the small `final` pack first,
>   and do not release a VM that holds a finished, unfetched policy at the usual limit. `launcher.json` still counts 9.5 h: reset it.
> - A new run gives a different policy. Report its score next to 39/50, never pick one of them by its score.
>
> **25 Dec 20:30, diffusion run training on an L4 since 21:37, 0.287 s per step, expected end about 06:15 on 26 Dec.** Om stopped it once at 20:30, then asked to start it again.
> It runs as the service `pb-diffusion` (systemd user unit, started with `systemd-run --user`), log `.local/diffusion-train.log`. Check with `systemctl --user status pb-diffusion`; stop with `systemctl --user stop pb-diffusion`,
> which releases the VM. If the laptop crashes, run `just diffusion-train 0` soon after: it attaches to the VM.
> - No L4 was free from 11:11 to 19:17, when the laptop stopped abruptly (rebooted 20:24). Nothing had been trained.
> - Units: 0.95 went missing on 25 Dec (181.26 -> 180.31) with no machine assigned through the CLI. HTTP 503 replies are
>   free: about 230 of them on 24 Dec left the balance unchanged. The 152.6 units of 22-23 Dec went in 22 h, 6.9 per hour,
>   more than one L4 (2.73) can use. So something outside this laptop's CLI log uses units; Om should check it.
>
> **25 Dec 04:25, ready for the diffusion run; waiting for Om's OK to spend about 24 units.** Om chose one seed. The protocol is
> fixed in SPEC, and `just diffusion-train 0` trains, saves, resumes and evaluates. The CPU rehearsal with a small network
> passed, including a stopped VM and a killed launcher (0.03 units, balance 181.26, 0 assignments).
> - Not tested: full-size 3 GB checkpoints, and the job on an L4.
> - The laptop seemed to be on a phone hotspot (gateway 172.20.10.1); one rehearsal download ran at 0.74 MB/s. The run downloads
>   about 14 GB and needs 0.6 MB/s, so use a proper network.
> - After the run: add the result to README, PLAN and STATUS; then fix shift levels and violation definitions in SPEC.
>
> **24 Dec 21:15, done.** Held transfer 84/150 (26, 34, 24 of 50). Last batch cost 0.22 units (182.37 -> 182.15), 0 assignments after. The held connection worked on a real L4, but only for 6 minutes, so it is not yet shown to prevent the 26-34 min losses. README, PLAN, STATUS, CHANGELOG and the figure are updated.
> - Open: the 152.6 unit drop of 22-23 Dec is still mostly unexplained; Om should check the Colab usage page before M2 spending.
> - M2 timing done 24 Dec 21:40: `results/diffusion-timing.json`, estimates in `docs/PLAN.md`. Balance 181.29, 0 assignments. Three diffusion seeds do not fit the budget.
> - Next: Om decides the M2 scope (suggested: one diffusion seed, 100,000 steps, batch 8, ~22 units). Then fix the protocol in SPEC, and make `act_job.py`/`launch_act.py` train diffusion: full checkpoints will be about 3 GB (estimate), 40 min or more at the ~1.3 MB/s seen here. Everything below in this section is history.
>
> **24 Dec 21:05, last batch failed in setup, no new episodes; needs Om's OK again.** L4 at 20:38, released 20:54, cost 0.69 units (183.06 -> 182.37), 0 assignments. All 25 policy parts arrived, then the VPN dropped the connection during the join/checksum call, which was not retried and was mislabelled "checksum mismatch". Fixed and tested: that step is resent safely, and VM calls are cut off after 90 s. The held connection was never reached, so it is still untested on a real VM. `.local/held-watch.sh` is ready as it is (BUDGET 0.8, batch 4 only).
>
> **24 Dec 20:40, seed 2: 4 of 5 batches saved, waiting for Om's OK for the last one (~0.5 units, cap 0.8).**
> - The approved run got an L4 at 19:56 and lost it at 20:22, in batch 5. Cost 1.03 units (184.09 -> 183.06), 0 assignments after. Batches 0-3 are in `.local/held/partial/`: held 16/40, standard 28/40 (partial, do not report as a result).
> - Likely cause: `run_held.sh` held no notebook connection; four held-run VMs were lost after 26-34 min, as on 21 Dec (RUNBOOK). It now holds one like `launch_act.py`; tested against the fake CLI only, not yet on a real VM.
> - Simulator seed 1002 differs from M1 (M1 fail, now standard success; held fail in this run), same GPU type and batch size, so outcomes are not exactly repeatable across runs. The "must match all 50" check in step 4 cannot pass: report the mismatch, do not rerun to remove it. The other 39 match.
> - To run: set BUDGET=0.8 in `.local/held-watch.sh`, then `setsid nohup systemd-inhibit bash .local/held-watch.sh &`; it does batch 4 only and merges. Then `just run` and step 4 below (steps 1-3 are done).
>
> **24 Dec, paused by Om before coding. Om approved "fix and rerun" (one more bounded seed-2 run, BUDGET 1.8, ~1.5 units; balance 184.09).** Nothing changed in code yet. To do, in order:
> 1. `scripts/colab/held_eval.py`: run seed 2 as 5 separate `lerobot-eval` calls of 10 episodes, `--seed=1000+10*i` (act_timing.eval_command needs a seed argument), writing `out/seed{S}.b{i}.json` after each; merge into `out/seed{S}.json` at the end. Accept `--skip-batches` so a rerun does only the missing ones.
> 2. `scripts/colab/run_held.sh` poll loop: download each finished batch file to `.local/held/partial/`; on start, pass the batches already on the laptop as `--skip-batches`; merge partials on the laptop into `results/act-held-seed2.json`.
> 3. Watchdog leak: a laptop `colab stop -s pb-held` watchdog (started 19:40 23 Dec, `sleep 5340`, likely from `tests/test_run_held.py`) outlived its run; killed by hand. Make tests use a different session name or FAKE colab only on PATH for the watchdog, and make the EXIT trap reliably kill it; add a test that no watchdog survives.
> 4. Check: per-batch standard successes must equal `results/act-seed2.json` on all 50 episodes (this also proves split batches reproduce M1), held ⊆ standard. Then README/PLAN/CHANGELOG, lint + tests, commit, push.
> Run: `setsid nohup systemd-inhibit bash .local/held-watch.sh &` (seed 2, L4/G4, MAX_RATE 5, BUDGET 1.8). Confirm with `colab usage` that Active assignments is 0 afterwards.
>
> **23 Dec 20:45, seed 2 lost to preemption.** Bounded run got an L4 at 20:09 (2.73/h), ran 4 of 5 batches (running success 47.5%), then Colab took the machine at 20:43 with the last batch at step 291/400. No result: held_eval.py writes only at the end. Cost 1.37 units (balance 184.09, 0 assignments); seed-2 attempts so far 1.81 units. Next: save results per batch of 10 so a preemption keeps finished batches, then one more bounded run (~1.5 units) once Om says yes.
>
> **23 Dec 18:55, seed 2 relaunched, bounded.** Om OK. run_held.sh now: `timeout` on every colab call (CALL_S 300); a VM-side watchdog calls google.colab runtime.unassign() at cap+GRACE_S (tested on a CPU VM 23 Dec: released in 20 s, laptop not needed, cost ~0); a laptop watchdog stops it too. Watcher: `.local/held-watch.sh` (seed 2, BUDGET 2.0 -> 0.73 h on an L4, worst case ~2.5 units). Balance before: 185.90.

> **23 Dec 18:45 - STOP, balance anomaly. Do not launch any Colab job until Om has looked.** Balance 338.51 (22 Dec 20:27) -> 185.90 (23 Dec 18:40), -152.6 units. Seed-2 watcher got an L4 at 20:28:13, then hung in the setup step (colab exec 'Connection was lost'; log stops 20:28:29). The 1.6 h/BUDGET cap is only enforced in the poll loop, so a hang in setup bypassed it, and reboots (22:53, 00:18, 15:38) killed the script without its stop trap. An orphaned L4 at 2.73 u/h for the full ~22 h would explain about 60 units, not 153; the rest is unexplained (two colab-mcp processes from another tool are running). Now: no active assignment. Fix needed before any rerun: cap every colab call with `timeout`, start a watchdog right after `colab new`, and test a VM-side self-release (runtime.unassign) so a dead laptop cannot leave a VM running.

> **22 Dec 19:42: Om OK for seeds 1-2 (~2.5 units); watcher restarted (`.local/held-watch.sh`, seeds 1 2, BUDGET 3.0).**
> **22 Dec 19:45, partial result.** Watcher got an L4 at 18:38 (2.73 u/h). Seed 0 done: held 26/50 (CP 37.4-66.3), standard 34/50 in the same run. M1 seed 0 had 33/50: episode 38 differs (M1 fail, here success) because this run used eval batch 25 and M1 used 10 (GPU batch-shape numerics); the other 49 match, held is a subset of standard. Default batch now 10. The laptop rebooted at 19:32 mid seed 1; watcher died, Colab released the VM (no active assignment). This run cost 1.20 units (341.08 -> 339.88); held total so far 2.47. Seeds 1 and 2 still to do (about 2.5 units on an L4) - needs Om's OK.

> **22 Dec 16:55, watcher running.** Om: CLAIX busy (keep it in PLAN), watch Colab for L4 or better. `.local/held-watch.sh` (detached, no AI tokens) runs `GPU_TYPES="L4 G4" MAX_RATE=5 BUDGET=3.5 NEW_TRIES=65 scripts/colab/run_held.sh 0 1 2`: up to ~12 h of asking; a machine above 5 units/h is released and that type dropped; the time cap shrinks to BUDGET/rate. Verdict line `watch run exit N` in `.local/held-chain.log`; results land in `results/act-held-seed*.json`. Then: verify standard_successes == M1 per episode, compute held CP intervals, update README/PLAN/CHANGELOG.

> **22 Dec 16:45, held re-scoring stopped, no results.** Spent 1.27 units (342.35 -> 341.08) on held attempts. L4 never free 13:23-15:38. T4 tries: (1) batch 25 OOM-killed at env start; (2) batch 10 hung in install, machine lost; (3) batch 10 OOM-killed at rollout step ~348/400 of the first batch after 23 min (~4 s/step: the T4 VM has 2 vCPUs, sim is CPU-bound; frames kept for videos + held episodes run the full 400 steps). **T4 cannot do this job** (150 eps would take ~6-7 h). Next: run on CLAIX/workstation CPUs (no Colab cost), or an L4 with `--eval.max_episodes_rendered=0`. Logs: `.local/held-t4-try*.log`, `.local/held/job.log`.

> **22 Dec 15:08 update:** no L4 free from 13:23 to 15:08 (0 units spent). Om: retry L4 until 15:38, else T4. `.local/held-fallback.sh` (detached) does this: kills the L4 retry loop, switches `run_held.sh` to `GPU_TYPE` (default L4; uncommitted edit), moves the old log to `.local/held-l4-attempt.log`, runs `GPU_TYPE=T4 scripts/colab/run_held.sh 0 1 2`. Verdicts in `.local/held-chain.log`.
- Why: gym-aloha scores success at first left-gripper contact and ends the episode (lenient). The stricter
  "held transfer" (left only, off the table, 50 steps) is defined in `docs/SPEC.md`.
- Code: `scripts/colab/held_eval.py` (VM, patches gym-aloha via a .pth file; standard success still comes from
  `max_rewards == 4`, which must match `results/act-seedN.json` episode for episode) and
  `scripts/colab/run_held.sh` (laptop; detached job, retries through VPN drops, cap MAX_HOURS=1.6).
- State at 13:30: first rehearsal failed (a part lost in a VPN drop; `colab exec` hid the error). Fixed: parts
  are checked and re-sent, steps print markers that are checked; covered by `tests/test_run_held.py`.
  A detached chain `.local/held-chain.sh` now runs the CPU rehearsal, then the L4 run only if it passed.
  Verdicts in `.local/held-chain.log`. Uploads take about 18 min per policy over the RWTH VPN.
- To resume: read `.local/held-chain.log` and the tail of `.local/held.log`; `colab sessions` shows `pb-held`
  while it runs. If the L4 run died, just run `scripts/colab/run_held.sh` again (about 3 units, needs the
  approval above, which covers one full run). Check standard successes match `results/act-seedN.json`.
- Steps: CPU rehearsal `run_held.sh --cpu 1` (log `.local/held-rehearse.log`), then `run_held.sh` on an L4
  (log `.local/held.log`). Results: `results/act-held-seed{0,1,2}.json`. Then add a held-transfer row to the
  README table, figure and `docs/PLAN.md`, update this file, commit and push.


- **Objective now:** publish this repo on GitHub as `infinityengi/policybrake` (public), with a demo GIF.
  Om asked for this on 22 Dec ("publish it in github ... professional and presentable").
- **Next objective:** M2, diffusion policy and shifts (see `docs/PLAN.md`).
- **Branch / HEAD / dirty:** main. Uncommitted: new README, `docs/assets/m1_success.svg`,
  `scripts/plot_results.py` + test, `scripts/colab/act_demo.py`, `scripts/colab/run_demo.sh`,
  `.github/workflows/ci.yml`, justfile `act-demo`/`run`, CHANGELOG, RUNBOOK. Remote: github.com/infinityengi/policybrake (public).
- **Verified facts:** ACT pooled 107/150 (71.3%, exact 95% interval 63.4-78.4%); per seed 33, 38, 36 of 50.
  Published references: ACT paper 50%, LeRobot release model 83% (one seed, 80k checkpoint). No retraining:
  the protocol forbids picking checkpoints by success. Balance 342.35 units. Policies in `.local/act/seedN/policy/`.
- **Done:** demo GIF `docs/assets/demo.gif` from `just act-demo 1` (Colab CPU, about 0.05 units) records 4 episodes, seeds 1000-1003.
  Log `.local/demo-seed1.log`; videos land in `.local/demo/seed1/demo/videos/`. If it failed, run it again.

## Steps left to publish (in order)
1. Turn the mp4s into a GIF under 5 MB (ffmpeg palette, about 10 fps, 480 px wide): one success and,
   if there is one, one failure. Save as `docs/assets/demo.gif`. Read `eval_info.json` for which succeeded.
2. Replace `<!-- DEMO -->` in README with the GIF and a one-line caption (success/failure, simulator seed).
3. `unset PYTHONPATH; just check` must pass. Then commit (repo identity, no AI trailers).
4. Done 22 Dec:
   `gh repo create infinityengi/policybrake --public --source . --push --description "Do failure alarms and safety filters make learned robot policies safer? Closed-loop study on ALOHA sim with LeRobot."`
   Add topics: robotics, imitation-learning, lerobot, safety, mujoco, act, conformal-prediction.
5. Check the CI run on GitHub goes green; fix it if not.

- **Colab approval:** the 21 Dec approval (three ACT runs) is used up: 34.1 units. The demo run is the
  only spend since (a few hundredths of a unit). Anything bigger needs Om's OK with a stated cost first.
- **Colab limits learned:** one GPU VM per account at a time (412 on a second); VMs can be lost for unknown
  reasons; checkpoints are 620 MB at about 1 MB/s; the contents API does not create folders. See RUNBOOK.
- **Then (M2):** time the diffusion policy with a short run, move evaluation to a cheaper machine
  (workstation or CLAIX CPUs), estimate M2 cost, ask Om.
- **Commands to resume:** `just check`, `colab sessions`, `colab usage`, `just run` (results table + figure)
- **Don't repeat:** Colab's Python 3.13 cannot install `labmaze`; use the Python 3.12 environment in
  `act_timing.py`. A sourced ROS shell breaks pytest: `unset PYTHONPATH` first. The RWTH VPN has caused DNS
  outages that killed Colab connections.
- **Don't touch:** the M1 protocol in `docs/SPEC.md`; never tune on test seeds (3000+).
