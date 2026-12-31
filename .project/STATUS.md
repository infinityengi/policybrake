# Status (2026-12-28)

- **Goal:** measure whether alarms and safety filters make learned arm policies safer in closed loop
- **Phase:** M1 and M2 done, M3 started: the arm filter is built and its margin fixed at 90% (0 of 120 tuning episodes with an overspeed), protected filter-only runs (V2) done. M1: ACT baseline 107/150 nominal successes (71.3%, 95% interval 63.4-78.4%); held transfer 84/150 (56.0%, 47.7-64.1%)
- **Health:** `just check` green, `just health` see output
- **Blockers:** none
- **M2 done (27 Dec 2026):** 900 protected episodes without alarm or filter, table in `docs/PLAN.md`. Violations without a shift: ACT 22/50, diffusion 8/50
- **M3 filter-only runs done (28 Dec 2026):** 200 episodes, nominal and camera-severe: violations 14 against 80 without the filter, held transfers 80 against 85, hard finger contacts unchanged (13 against 12). Table in `docs/PLAN.md`
- **Next milestone:** M3, alarm (V1) and both together (V3), four-way comparison (28 Feb 2027). 15.7 units are available above the reserve
