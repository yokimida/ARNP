"""Exercise control commands on disk without launching costly worker processes."""

import json
import os

import pytest

from arnp import control


@pytest.fixture
def isolated_control(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    launches = []
    worker_pid = 999_991
    monkeypatch.setattr(control, "RUNS_ROOT", root)
    monkeypatch.setattr(control, "resource_guard", lambda **kwargs: None)
    monkeypatch.setattr(control.psutil, "pid_exists", lambda pid: pid == worker_pid)

    def launch_stub(run_id, resume=False):
        launches.append((run_id, resume))
        control.atomic_json(root / run_id / "status.json", {
            "status": "starting", "pid": worker_pid, "step": 0,
        })

    monkeypatch.setattr(control, "_launch", launch_stub)
    return root, launches, worker_pid


def read_disk(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_start_creates_real_command_and_configuration_files(isolated_control):
    root, launches, _ = isolated_control
    run_id = control.start_run({"hidden_size": 64, "train_steps": 2, "seed": 19})
    assert launches == [(run_id, False)]
    assert read_disk(root / run_id / "command.json") == {"action": "run"}
    configuration = read_disk(root / run_id / "config.json")
    assert configuration["hidden_size"] == 64
    assert configuration["train_steps"] == 2
    assert configuration["seed"] == 19
    assert control.load_status(run_id)["status"] == "starting"


def test_pause_resume_and_stop_are_cooperative_file_commands(isolated_control):
    root, launches, pid = isolated_control
    run_id = control.start_run({})
    folder = root / run_id
    control.atomic_json(folder / "status.json", {"status": "running", "pid": pid, "step": 4})
    control.command_run(run_id, "pause")
    assert read_disk(folder / "command.json") == {"action": "pause"}
    # Only the worker can acknowledge a pause after it completes its current step.
    assert read_disk(folder / "status.json")["status"] == "running"

    control.atomic_json(folder / "status.json", {"status": "paused", "pid": pid, "step": 5})
    control.command_run(run_id, "resume")
    assert read_disk(folder / "command.json") == {"action": "run"}
    assert launches == [(run_id, False)]
    control.command_run(run_id, "stop")
    assert read_disk(folder / "command.json") == {"action": "stop"}
    assert launches == [(run_id, False)]


@pytest.mark.parametrize("status", ["starting", "running", "paused", "pausing", "stopping"])
def test_start_refuses_a_second_active_worker(isolated_control, status):
    root, launches, pid = isolated_control
    run_id = control.start_run({})
    control.atomic_json(root / run_id / "status.json", {"status": status, "pid": pid})
    with pytest.raises(RuntimeError, match="activo"):
        control.start_run({"seed": 20})
    assert len(launches) == 1
    assert len(list(root.iterdir())) == 1


@pytest.mark.parametrize("status", ["starting", "running", "paused", "pausing", "stopping"])
def test_dead_worker_is_reported_as_interrupted(isolated_control, monkeypatch, status):
    root, _, pid = isolated_control
    run_id = control.start_run({})
    control.atomic_json(root / run_id / "status.json", {"status": status, "pid": pid})
    monkeypatch.setattr(control.psutil, "pid_exists", lambda _: False)
    assert control.load_status(run_id)["status"] == "interrupted"
    assert control.list_runs()[0]["status"] == "interrupted"
    # A successful terminal status is valid even after its process exits.
    control.atomic_json(root / run_id / "status.json", {"status": "completed", "pid": pid})
    assert control.load_status(run_id)["status"] == "completed"


@pytest.mark.parametrize("status", ["stopped", "interrupted", "failed"])
def test_resume_after_worker_exit_requires_checkpoint(isolated_control, status):
    root, launches, _ = isolated_control
    run_id = control.start_run({})
    control.atomic_json(root / run_id / "status.json", {"status": status})
    with pytest.raises(ValueError, match="checkpoint"):
        control.command_run(run_id, "resume")
    assert launches == [(run_id, False)]


@pytest.mark.parametrize("status", ["stopped", "interrupted", "failed"])
def test_resume_checkpoint_launches_a_replacement_worker(isolated_control, status):
    root, launches, _ = isolated_control
    run_id = control.start_run({})
    folder = root / run_id
    control.atomic_json(folder / "status.json", {"status": status})
    # API control only verifies existence; runner tests validate checkpoint content.
    (folder / "checkpoint.pt").write_bytes(b"controlled test fixture")
    control.command_run(run_id, "resume")
    assert read_disk(folder / "command.json") == {"action": "run"}
    assert launches == [(run_id, False), (run_id, True)]


@pytest.mark.parametrize("other_status", ["starting", "running", "paused", "pausing", "stopping"])
def test_resume_refuses_another_worker_still_active(isolated_control, other_status):
    root, launches, pid = isolated_control
    first = control.start_run({})
    control.atomic_json(root / first / "status.json", {"status": "stopped"})
    (root / first / "checkpoint.pt").write_bytes(b"controlled test fixture")
    second = control.start_run({"seed": 20})
    control.atomic_json(root / second / "status.json", {"status": other_status, "pid": pid})
    with pytest.raises(RuntimeError, match="activo"):
        control.command_run(first, "resume")
    assert launches == [(first, False), (second, False)]


@pytest.mark.parametrize("run_id", ["", ".", "..", "../outside", "nested/run"])
def test_run_id_rejects_traversal(isolated_control, run_id):
    with pytest.raises(ValueError, match="Identificador"):
        control.run_path(run_id)


def test_run_id_rejects_absolute_path(isolated_control, tmp_path):
    with pytest.raises(ValueError, match="Identificador"):
        control.run_path(str(tmp_path / "outside"))


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
def test_run_id_rejects_windows_backslash_traversal(isolated_control):
    with pytest.raises(ValueError, match="Identificador"):
        control.run_path("..\\outside")


def test_invalid_commands_do_not_create_runs(isolated_control):
    root, _, _ = isolated_control
    with pytest.raises(ValueError, match="inválido"):
        control.command_run("missing", "pause")
    run_id = control.start_run({})
    with pytest.raises(ValueError, match="inválido"):
        control.command_run(run_id, "arbitrary-code")
    assert read_disk(root / run_id / "command.json") == {"action": "run"}


def test_atomic_lock_refuses_another_live_launch(isolated_control):
    with control.worker_lock():
        with pytest.raises(RuntimeError, match="activo"):
            control.start_run({})


def test_reused_pid_is_not_treated_as_our_worker(isolated_control, monkeypatch):
    root, _, pid = isolated_control
    run_id = control.start_run({})
    control.atomic_json(root / run_id / "status.json", {"status": "running", "pid": pid, "process_created": -1})
    assert control.load_status(run_id)["status"] == "interrupted"
