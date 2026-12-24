import os
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "scripts" / "colab" / "run_timing.sh"
NO_GPU = "echo '[colab] Backend returned HTTP 503 while allocating L4.'; exit 1"


def launch(tmp_path, run_body, balance="376.78", args=()):
    """Run a copy of the launcher against a fake `colab` command; return the process and launch count."""
    script = tmp_path / "scripts" / "colab" / "run_timing.sh"
    script.parent.mkdir(parents=True)
    (tmp_path / "results").mkdir()
    shutil.copy(SRC, script)
    fake = tmp_path / "bin" / "colab"
    fake.parent.mkdir()
    fake.write_text(
        "#!/usr/bin/env bash\n"
        f'case "$1" in usage) echo "Current balance: {balance} compute units";;\n'
        f'run) echo x >> "{tmp_path}/runs"; n=$(wc -l < "{tmp_path}/runs"); {run_body};;\nesac\n'
    )
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}", "TRIES": "3", "RETRY_S": "0"}
    proc = subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True, timeout=30)
    runs = tmp_path / "runs"
    return proc, len(runs.read_text().split()) if runs.exists() else 0


def test_retries_until_a_gpu_is_free(tmp_path):
    body = f"if [ $n -lt 3 ]; then {NO_GPU}; fi; echo 'RESULT_JSON {{\"s_per_step\": 0.1}}'"
    proc, runs = launch(tmp_path, body)
    assert (proc.returncode, runs) == (0, 3)
    assert (tmp_path / "results" / "act-timing.json").exists()


@pytest.mark.parametrize(("body", "expected"), [(NO_GPU, 3), ("echo 'pip failed'; exit 1", 1)])
def test_gives_up_and_never_repeats_a_real_failure(tmp_path, body, expected):
    proc, runs = launch(tmp_path, body)
    assert proc.returncode != 0
    assert runs == expected


def test_refuses_to_run_on_a_low_balance(tmp_path):
    proc, runs = launch(tmp_path, "exit 0", balance="60.00")
    assert proc.returncode != 0
    assert runs == 0


def test_failed_result_is_not_tracked(tmp_path):
    proc, _ = launch(tmp_path, 'echo \'RESULT_JSON {"error": "x"}\'; exit 1')
    assert proc.returncode != 0
    assert (tmp_path / ".local" / "colab" / "last-result.json").exists()
    assert not (tmp_path / "results" / "act-timing.json").exists()


def test_rehearsal_asks_for_no_gpu(tmp_path):
    body = f'echo "$@" > {tmp_path}/args; echo \'RESULT_JSON {{"s_per_step": 0.1}}\''
    proc, _ = launch(tmp_path, body, args=["rehearse"])
    assert proc.returncode == 0
    sent = (tmp_path / "args").read_text()
    assert "--gpu" not in sent and "--device cpu" in sent
    assert not (tmp_path / "results" / "act-timing.json").exists()


def test_diffusion_run_has_its_own_result_and_releases_the_vm(tmp_path, monkeypatch):
    monkeypatch.setenv("POLICY", "diffusion")
    monkeypatch.setenv("LIMIT_MIN", "40")
    body = f'echo "$@" > {tmp_path}/args; echo \'RESULT_JSON {{"s_per_step": 0.1}}\''
    proc, _ = launch(tmp_path, body)
    assert proc.returncode == 0
    sent = (tmp_path / "args").read_text()
    assert "--policy diffusion" in sent
    assert "--release-after-s 3000" in sent  # 40 minutes plus 10
    assert (tmp_path / "results" / "diffusion-timing.json").exists()
    assert not (tmp_path / "results" / "act-timing.json").exists()
