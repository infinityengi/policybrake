# Handoff (updated 2026-12-22, by Claude Code)

- **Objective:** M2, diffusion policy and distribution shifts.
- **Current state:** M1 is done. Results and costs are in `docs/PLAN.md` ("M1 result").
- **Branch / HEAD / dirty:** main / see `git log -1` / clean. No GitHub remote yet; creating one needs Om's OK.
- **Verified facts:** ACT pooled 107/150 (71.3%, exact 95% interval 63.4-78.4%); per seed 33, 38, 36 of 50.
  Balance 342.35 units. Trained policies are in `.local/act/seedN/policy/` (not tracked).
- **Colab approval:** the 21 Dec approval (three ACT runs) is used up: 34.1 units. Any new run needs Om's OK
  with a stated cost first.
- **Colab limits learned:** one GPU VM per account at a time (412 on a second); VMs can be lost for unknown
  reasons; checkpoints are 620 MB and download at about 1 MB/s. See RUNBOOK.
- **EXACT next action:** time the diffusion policy (a short run like `act_timing.py`), estimate M2 cost, ask Om.
  Also time evaluation with more parallel episodes or on CPU, since evaluation costs more than training.
- **Commands to resume:** `just check`, `colab sessions`, `colab usage`
- **Don't repeat:** Colab's Python 3.13 cannot install `labmaze`; use the Python 3.12 environment in `act_timing.py`.
  A sourced ROS shell breaks pytest: `unset PYTHONPATH` first.
- **Don't touch:** the M1 protocol in `docs/SPEC.md`; never tune on test seeds (3000+).
