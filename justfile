# just --list
set shell := ["bash", "-euo", "pipefail", "-c"]

# project-specific recipes go above the kit block

# tiny CPU run on Colab to catch install and simulator errors before using a GPU
colab-rehearse:
    scripts/colab/run_timing.sh rehearse

# time ACT on a Colab L4 (spends about 1-3 compute units)
colab-timing *ARGS:
    scripts/colab/run_timing.sh {{ARGS}}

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
    uv run pytest -q

# run the project
run:
    @echo "nothing to run yet"

# read-only health report (PROJECT_OS section 15)
health:
    @if [ -x "$HOME/workspace-kit/scripts/kit-health.sh" ]; then "$HOME/workspace-kit/scripts/kit-health.sh" --project .; else echo "kit not installed: git clone the kit and run kit-install.sh"; fi
# kit:end justfile
