import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "scripts" / "colab" / "act_timing.py"
spec = importlib.util.spec_from_file_location("act_timing", SRC)
act = importlib.util.module_from_spec(spec)
spec.loader.exec_module(act)


def test_seconds_per_step_ignores_warm_up():
    # two slow warm-up intervals, then 100 steps every 10 s
    assert act.seconds_per_step([0, 60, 90, 100, 110, 120], log_freq=100) == pytest.approx(0.1)


def test_seconds_per_step_needs_enough_lines():
    with pytest.raises(ValueError):
        act.seconds_per_step([0, 10, 20], log_freq=100)


def test_project_cost():
    assert act.project_cost(0.18, 100_000, 2.73) == {"steps": 100_000, "hours": 5.0, "units": 13.7}


def test_step_line_matches_only_metric_lines():
    line = (
        "INFO 2026-12-21 ot_train.py:887 step:1K smpl:8K ep:20 epch:0.40 loss:3.1 updt_s:0.081 data_s:0.002"
    )
    assert act.STEP_LINE.search(line)
    assert not act.STEP_LINE.search("INFO Checkpoint policy after step 1500")


def test_run_collects_step_times():
    stamps = []
    act.run([sys.executable, "-c", "print('step:1 updt_s:0.1'); print('other')"], 30, stamps)
    assert len(stamps) == 1


def test_run_reports_failure_and_time_limit():
    with pytest.raises(SystemExit, match="exited with 3"):
        act.run([sys.executable, "-c", "raise SystemExit(3)"], 30)
    with pytest.raises(SystemExit, match="limit"):
        act.run([sys.executable, "-c", "import time; time.sleep(20)"], 0.5)


def test_nothing_is_pushed_to_the_hub():
    assert "--policy.push_to_hub=false" in act.train_command("o", 10, 5, 8, 2, "cuda")


def test_install_uses_python_312_and_wheels_only():
    venv, install = act.install_commands("cuda")[1:]
    assert venv[venv.index("--python") + 1] == "3.12"
    assert install[install.index("--only-binary") + 1] == ":all:"
    assert install[install.index("--torch-backend") + 1] == "cu130"
    assert act.train_command("o", 10, 5, 8, 2, "cuda")[0].startswith(str(act.VENV))


def test_run_clears_colab_python_settings(monkeypatch, capfd):
    monkeypatch.setenv("PYTHONPATH", "/env/python")
    monkeypatch.setenv("MPLBACKEND", "module://inline")
    code = "import os; print('leaked', [k for k in ('PYTHONPATH', 'MPLBACKEND') if k in os.environ])"
    act.run([sys.executable, "-c", code], 30)
    assert "leaked []" in capfd.readouterr().out
