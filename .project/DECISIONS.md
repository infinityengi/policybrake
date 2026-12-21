# Decisions

Newest first. Context → decision → alternatives → consequences, 5–10 lines each.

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
