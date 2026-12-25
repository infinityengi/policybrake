# Decisions

Newest first. Context → decision → alternatives → consequences, 5–10 lines each.

## 2026-12-25: one diffusion seed for M2
- Context: three seeds of both policies need about 125 Colab units (estimate), and about 91 are above the reserve.
- Decision (Om): train one diffusion seed. It is tested alongside the ACT policy of the same seed, 0.
- Alternatives: three seeds (over budget); fewer training steps (no longer comparable with M1).
- Consequences: no claim about variation between diffusion training runs or about policy types in general.

## 2026-12-21: detached Colab training with checkpoints fetched to the laptop
- Context: a full ACT run takes over 3 h; `colab run` loses everything if the connection or the VM goes.
- Decision: a detached job on the VM, a polling launcher on the laptop, checkpoints in checksummed 48 MB parts.
- Alternatives: Google Drive (needs a sign-in on each VM); Hugging Face Hub (would put a token on the VM).
- Consequences: at most 20,000 steps (about 40 min, 2 units) are lost with a VM; the laptop must stay on.

## 2026-12-21: Python 3.12 environment on Colab, CPU rehearsal before GPU jobs
- Context: Colab runs Python 3.13; `labmaze` has wheels only up to 3.12, so the first L4 run failed at install.
- Decision: build a 3.12 environment with a pinned `uv`, wheels only, packages as of 2026-12-21; rehearse on CPU.
- Alternatives: build `labmaze` from source; drop the ALOHA simulator.
- Consequences: about 30 s of extra setup; install errors cost about 0.01 units and no GPU wait.

## 2026-12-21: ALOHA cube transfer in MuJoCo with LeRobot 0.7.1
- Context: first policy and task, trained on Colab; the laptop has a 4 GB GPU and little free disk.
- Decision: ACT on `AlohaTransferCube-v0`, LeRobot installed on the GPU host only, version pinned.
- Alternatives: Isaac Lab (Colab support not confirmed); PushT (not a robot arm); LIBERO (kept for SmolVLA).
- Consequences: contact and joint limits can be tested; `safefilter` needs a new arm model later.

## 2026-12-21: adopt PROJECT_OS v1.3.0 baseline
- Context: new or existing personal project, set up from ~/workspace-kit.
- Decision: lean core (AGENTS.md, .project/, justfile, pre-commit with gitleaks).
- Alternatives: no structure; a heavier template.
- Consequences: `just check` gates work; kit updates arrive via `kit-sync.sh` with diffs first.
