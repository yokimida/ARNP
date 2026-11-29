"""Exercise cooperative controls after actual online weight changes."""

import torch

from arnp.config import ExperimentConfig
from arnp.control import atomic_json, read_json
from arnp import runner


def test_pause_then_stop_mid_support_and_resume_exactly(tmp_path, monkeypatch):
    cfg = ExperimentConfig(hidden_size=16, train_steps=2, support_examples=3,
                           query_examples=8, batch_size=4, checkpoint_every=2,
                           device="cpu")
    complete_folder = tmp_path / "uninterrupted"
    controlled_folder = tmp_path / "controlled"
    runner.run_experiment(cfg, complete_folder)
    original_append = runner._append_csv
    original_read = runner.read_json
    feedback_steps, paused_checks = [], []

    def append_with_control(path, row, fields):
        original_append(path, row, fields)
        if path.parent != controlled_folder or path.name != "metrics.csv" or row.get("phase") != "support":
            return
        feedback_steps.append(row["step"])
        if len(feedback_steps) == 1:
            atomic_json(controlled_folder / "command.json", {"action": "pause"})
        elif len(feedback_steps) == 2:
            atomic_json(controlled_folder / "command.json", {"action": "stop"})

    def read_with_resume(path, default=None):
        # The production trainer runs on its process's main thread. Hook its
        # actual cooperative file poll instead of moving PyTorch into a thread.
        if path == controlled_folder / "command.json":
            status = original_read(controlled_folder / "status.json")
            if status.get("status") == "paused" and not paused_checks:
                paused_model, payload = runner.load_model(controlled_folder / "checkpoint.pt")
                assert status["step"] == cfg.train_steps + 1
                assert payload["next_index"] == cfg.train_steps + 1
                assert int(paused_model.plastic_updates) == 1
                assert paused_model.readout_fast.norm() > 0
                assert payload["temporal_state"]["h"].abs().sum() > 0
                paused_checks.append(payload["next_index"])
                atomic_json(controlled_folder / "command.json", {"action": "run"})
        return original_read(path, default)

    monkeypatch.setattr(runner, "_append_csv", append_with_control)
    monkeypatch.setattr(runner, "read_json", read_with_resume)
    runner.run_experiment(cfg, controlled_folder)
    assert paused_checks == [cfg.train_steps + 1]
    stopped = read_json(controlled_folder / "status.json")
    assert stopped["status"] == "stopped"
    assert stopped["step"] == cfg.train_steps + 2
    stopped_model, stopped_payload = runner.load_model(controlled_folder / "checkpoint.pt")
    assert stopped_payload["next_index"] == cfg.train_steps + 2
    assert int(stopped_model.plastic_updates) == 2
    # Restart from disk. Parameters, fast and consolidated connections, and
    # counters must match an uninterrupted execution exactly.
    atomic_json(controlled_folder / "command.json", {"action": "run"})
    runner.run_experiment(cfg, controlled_folder, resume=True)
    reference, reference_payload = runner.load_model(complete_folder / "checkpoint.pt")
    resumed, resumed_payload = runner.load_model(controlled_folder / "checkpoint.pt")
    assert reference_payload["next_index"] == resumed_payload["next_index"]
    for name, tensor in reference.state_dict().items():
        assert torch.equal(tensor, resumed.state_dict()[name]), name
    assert read_json(controlled_folder / "status.json")["status"] == "completed"
