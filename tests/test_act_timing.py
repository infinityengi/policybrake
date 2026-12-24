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


def test_diffusion_adds_its_package_and_policy_type():
    assert act.install_commands("cuda", "diffusion")[-1][-1] == "lerobot[training,aloha,diffusion]==0.7.1"
    assert act.install_commands("cuda")[-1][-1] == act.LEROBOT
    assert "--policy.type=diffusion" in act.train_command("o", 10, 5, 8, 2, "cuda", "diffusion")
    assert "--policy.type=act" in act.train_command("o", 10, 5, 8, 2, "cuda")


def run_main(monkeypatch, capsys, tmp_path, fail_on=None, args=()):
    commands = []

    def fake_run(cmd, limit_s, stamps=None):
        commands.append(cmd)
        if fail_on and fail_on in cmd:
            raise SystemExit("out of memory")
        if stamps is not None:
            stamps.extend(range(0, 80, 10))
        return 10.0

    monkeypatch.setattr(act, "run", fake_run)
    monkeypatch.setattr(act, "OUT", tmp_path)
    monkeypatch.setattr(act, "host_block", dict)
    code = act.main(["--policy", "diffusion", "--eval-batch", "10", "--also-batch", "64", *args])
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("RESULT_JSON ")][-1]
    return code, act.json.loads(line.removeprefix("RESULT_JSON ")), commands


def test_second_batch_size_is_timed_after_the_evaluation(monkeypatch, capsys, tmp_path):
    code, result, commands = run_main(monkeypatch, capsys, tmp_path)
    assert code == 0
    assert result["policy"] == "diffusion"
    assert "diffusion" in result["lerobot"]
    assert result["eval"]["batch"] == 10
    assert result["also"]["batch"] == 64 and result["also"]["s_per_step"] == 0.1
    assert "--batch_size=64" in commands[-1]


def test_second_batch_size_running_out_of_memory_keeps_the_main_result(monkeypatch, capsys, tmp_path):
    code, result, _ = run_main(monkeypatch, capsys, tmp_path, fail_on="--batch_size=64")
    assert code == 0
    assert result["s_per_step"] == 0.1
    assert result["also"] == {"batch": 64, "error": "out of memory"}


def test_vm_releases_itself_only_when_asked(monkeypatch, capsys, tmp_path):
    started = []
    monkeypatch.setattr(act.subprocess, "Popen", lambda cmd, **k: started.append(cmd))
    run_main(monkeypatch, capsys, tmp_path)
    assert started == []
    run_main(monkeypatch, capsys, tmp_path, args=["--release-after-s", "3000"])
    assert len(started) == 1
    assert "time.sleep(3000)" in started[0][-1] and "runtime.unassign()" in started[0][-1]
