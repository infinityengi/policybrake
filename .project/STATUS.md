# Status (2026-12-27)

- **Goal:** measure whether alarms and safety filters make learned arm policies safer in closed loop
- **Phase:** M1 and M2 done, M3 started: the arm filter is built and its margin fixed at 90% (0 of 120 tuning episodes with an overspeed), no protected run with it yet. M1: ACT baseline 107/150 nominal successes (71.3%, 95% interval 63.4-78.4%); held transfer 84/150 (56.0%, 47.7-64.1%)
- **Health:** `just check` green, `just health` see output
- **Blockers:** none
- **M2 done (27 Dec 2026):** 900 protected episodes without alarm or filter, table in `docs/PLAN.md`. Violations without a shift: ACT 22/50, diffusion 8/50
- **Next milestone:** M3, alarm, filter and four-way comparison (28 Feb 2027). First decide where it runs: about 64 units (estimate) are needed for the full comparison, 20.5 are available above the reserve
