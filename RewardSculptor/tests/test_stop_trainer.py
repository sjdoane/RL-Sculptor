"""Stop ends the sculpt worker with SIGTERM; its local trainer must end too.

Real processes and signals: pytest -> worker (`_run_with_cleanup`) -> trainer
(`_mjlab_runner.main` with a stub instead of mjlab). The trainer holds a FIFO
open, so end-of-file on our side means that it is gone, without polling PIDs.
"""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from sculptor.adapters.mjlab import _run_with_cleanup

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX pipes")

_TRAINER = """
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
import sculptor.adapters._mjlab_runner as runner_mod

def stub(args):
{body}

runner_mod._cmd_vram_probe = stub
runner_mod.main()
"""

_WORKER = """
import os, sys
from sculptor.adapters.mjlab import _run_with_cleanup
_run_with_cleanup(sys.argv[1:], env=dict(os.environ))
"""

_SILENT = """
    fifo = open(args.task_id, "w")
    print(os.getpid(), file=fifo, flush=True)
    time.sleep(120)
"""

# Writes half a checkpoint, then waits for the test before the other half.
_SAVING = """
    fifo = open(args.task_id, "w")
    folder = Path(args.task_id).parent

    def save(path):
        with open(path, "w") as f:
            f.write("half,")
            f.flush()
            print(os.getpid(), file=fifo, flush=True)
            while not (folder / "go").exists():
                time.sleep(0.01)
            f.write("whole")

    runner = SimpleNamespace(save=save)
    runner_mod._save_under_lock(runner)
    runner.save(str(folder / "model_50.pt"))
    time.sleep(120)
"""


def _trainer_cmd(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "trainer.py"
    script.write_text(_TRAINER.format(body=body), encoding="utf-8")
    return [sys.executable, str(script), "vram-probe",
            "--task-id", str(tmp_path / "fifo")]


@contextmanager
def _running(tmp_path: Path, body: str):
    """Yield (worker, fifo) once the trainer is up; leave nothing behind."""
    os.mkfifo(tmp_path / "fifo")
    fifo = os.open(tmp_path / "fifo", os.O_RDONLY | os.O_NONBLOCK)
    worker = subprocess.Popen(
        [sys.executable, "-c", _WORKER, *_trainer_cmd(tmp_path, body)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    trainer = None
    try:
        assert select.select([fifo], [], [], 60)[0], "trainer did not start"
        line = os.read(fifo, 64)
        assert line, "trainer died at start"
        trainer = int(line)
        yield worker, fifo
    finally:
        worker.kill()
        worker.wait()
        if trainer is not None and not _gone(fifo, 0):
            os.kill(trainer, signal.SIGKILL)
        os.close(fifo)


def _gone(fifo: int, timeout: float) -> bool:
    return bool(select.select([fifo], [], [], timeout)[0])


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_silent_trainer_ends_with_its_worker(tmp_path: Path, sig: int) -> None:
    with _running(tmp_path, _SILENT) as (worker, fifo):
        assert not _gone(fifo, 0.2)
        worker.send_signal(sig)
        assert worker.wait(timeout=10) == -sig  # reported as before
        assert _gone(fifo, 10), "the trainer outlived its worker"


def test_checkpoint_being_written_is_finished_first(tmp_path: Path) -> None:
    with _running(tmp_path, _SAVING) as (worker, fifo):
        worker.terminate()
        worker.wait(timeout=10)
        assert not _gone(fifo, 0.3), "ended in the middle of a checkpoint"
        (tmp_path / "go").touch()
        assert _gone(fifo, 10)
        assert (tmp_path / "model_50.pt").read_text() == "half,whole"


@pytest.mark.parametrize("code", [0, 3])
def test_finish_and_error_are_reported_as_before(tmp_path: Path, code: int) -> None:
    fds = len(os.listdir("/dev/fd"))
    done = _run_with_cleanup(
        _trainer_cmd(tmp_path, f"""
    print("SCULPTOR_PARENT_PIPE_FD" in os.environ)
    print("why", file=sys.stderr)
    sys.exit({code})
"""),
        env=dict(os.environ),
    )
    assert (done.returncode, done.stdout, done.stderr) == (code, "False\n", "why\n")
    with pytest.raises(FileNotFoundError):
        _run_with_cleanup([str(tmp_path / "missing")], env=dict(os.environ))
    assert len(os.listdir("/dev/fd")) == fds


@pytest.mark.parametrize("value", [None, "987", "junk"])
def test_trainer_without_a_parent_pipe_is_left_alone(
    tmp_path: Path, value: str | None,
) -> None:
    """Remote runs and a shell set no pipe; a wrong value must not end a run."""
    env = {k: v for k, v in os.environ.items() if k != "SCULPTOR_PARENT_PIPE_FD"}
    if value is not None:
        env["SCULPTOR_PARENT_PIPE_FD"] = value
    done = subprocess.run(
        _trainer_cmd(tmp_path, "    time.sleep(0.3)\n    sys.exit(7)"),
        env=env, stdin=subprocess.DEVNULL, capture_output=True,
        timeout=60, check=False,
    )
    assert done.returncode == 7
