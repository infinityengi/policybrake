# just --list
set shell := ["bash", "-euo", "pipefail", "-c"]

# project-specific recipes go above the kit block

# tiny CPU run on Colab to catch install and simulator errors before using a GPU
colab-rehearse:
    scripts/colab/run_timing.sh rehearse

# time ACT on a Colab L4 (spends about 1-3 compute units)
colab-timing *ARGS:
    scripts/colab/run_timing.sh {{ARGS}}

# rehearse the full training job on a Colab CPU machine: train, save, resume on a new VM, evaluate
act-rehearse *ARGS:
    python3 scripts/colab/launch_act.py --seed 0 --tag rehearse --device cpu --max-hours 0.6 --poll-s 20 \
        --steps 6 --save-freq 2 --log-freq 1 --batch 2 --workers 2 --episodes 2 --eval-batch 2 {{ARGS}}

# train and evaluate ACT for one seed on a Colab L4 (about 10 units); run it again to resume
act-train SEED *ARGS:
    systemd-inhibit --what=sleep:idle --mode=block --who=policybrake --why="ACT training" \
        python3 scripts/colab/launch_act.py --seed {{SEED}} {{ARGS}}

# the same rehearsal for the diffusion policy, with a small network so that checkpoints stay small
diffusion-rehearse *ARGS:
    just act-rehearse --policy diffusion --tag rehearse-diffusion \
        "'--train-arg=--policy.down_dims=[64,128,256]'" {{ARGS}}

# train and evaluate the diffusion policy for one seed on a Colab L4 (about 24 units); run it again to resume
diffusion-train SEED *ARGS:
    systemd-inhibit --what=sleep:idle --mode=block --who=policybrake --why="diffusion training" \
        python3 scripts/colab/launch_act.py --policy diffusion --seed {{SEED}} {{ARGS}}

# record demo videos of a trained policy on a Colab CPU machine (a few hundredths of a unit)
act-demo SEED EPISODES="4":
    scripts/colab/run_demo.sh {{SEED}} {{EPISODES}}

# M2 pilot: both policies, nominal and the four severe conditions, 100 episodes on a Colab L4 (about 3 units)
pilot *ARGS:
    systemd-inhibit --what=sleep:idle --mode=block --who=policybrake --why="M2 pilot" \
        python3 scripts/colab/launch_shift.py {{ARGS}}

# M2 protected runs: both policies, all nine conditions, 900 episodes on the test seeds (about 22 units, 8 h, L4)
protected *ARGS:
    systemd-inhibit --what=sleep:idle --mode=block --who=policybrake --why="M2 protected runs" \
        python3 scripts/colab/launch_shift.py --protected {{ARGS}}

# the pilot job with ACT and 4 episodes on a Colab CPU machine (a few hundredths of a unit)
pilot-rehearse *ARGS:
    python3 scripts/colab/launch_shift.py --rehearse --poll-s 20 {{ARGS}}

# rehearse the arm filter with ACT and 4 episodes on a Colab CPU machine (about 0.05 units)
filter-rehearse *ARGS:
    python3 scripts/colab/launch_shift.py --rehearse --margin 0.9 --poll-s 20 {{ARGS}}

# tuning run of the arm filter: both policies, 3 conditions, 120 episodes on seeds 2500-2519 (about 3 units, L4)
filter-tune MARGIN *ARGS:
    systemd-inhibit --what=sleep:idle --mode=block --who=policybrake --why="M3 filter tuning" \
        python3 scripts/colab/launch_shift.py --tune --margin {{MARGIN}} {{ARGS}}

# M3 protected runs with the arm filter (V2): both policies, 2 conditions, 200 episodes on the seeds of M2 (about 5 units, 2 h, L4)
filter-protected *ARGS:
    systemd-inhibit --what=sleep:idle --mode=block --who=policybrake --why="M3 protected runs" \
        python3 scripts/colab/launch_shift.py --protected --margin 0.9 {{ARGS}}

# test the shifts, violation checks and arm filter in the real simulator (small download, CPU, no Colab)
test-sim *ARGS:
    env -u PYTHONPATH MUJOCO_GL=egl uv run --no-project --python 3.12 --with gym-aloha==0.1.5 \
        --with mujoco==3.8.1 --with dm-control==1.0.41 --with pytest pytest -q tests/test_shift_sim.py tests/test_arm_filter.py {{ARGS}}

# test the arm filter on the human demonstrations (CPU, about 1 minute, no Colab); DATASET_DIR holds the parquet files
filter-check DATASET_DIR:
    env -u PYTHONPATH MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run scripts/filter_check.py {{DATASET_DIR}}

# kit:start justfile
# install hooks and project deps
setup:
    pre-commit install
    uv sync

# everything that must pass before "done"
check:
    pre-commit run --all-files
    just test

# run the tests
test:
    uv run ruff check .
    uv run ruff format --check .
    uv run pytest -q -n 4 --maxschedchunk 1

# run the project
run:
    python3 scripts/plot_results.py

# read-only health report (PROJECT_OS section 15)
health:
    @if [ -x "$HOME/workspace-kit/scripts/kit-health.sh" ]; then "$HOME/workspace-kit/scripts/kit-health.sh" --project .; else echo "kit not installed: git clone the kit and run kit-install.sh"; fi
# kit:end justfile
