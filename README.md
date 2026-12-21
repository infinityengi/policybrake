# policybrake

**Do failure alarms and safety filters make a learned robot policy safer, or do they only stop it more often?**

policybrake trains small imitation-learning policies on a simulated arm task, stresses them with
conditions they were not trained on, and compares four versions of each policy in closed loop:
unprotected, alarm only, safety filter only, and both.

Status: setup. No results yet. See [docs/SPEC.md](docs/SPEC.md) for the question and method, and
[docs/PLAN.md](docs/PLAN.md) for milestones. Simulation only.

```bash
just setup
just check
```

License: Apache-2.0.
