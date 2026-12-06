from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from arnp.config import ExperimentConfig
from arnp.control import atomic_json
from arnp.runner import evaluate, load_model, model_config, run_experiment
from arnp.models import build_model
from arnp.tasks import TaskSpec


def small_config(**kw):
    return ExperimentConfig(hidden_size=16, train_steps=2, support_examples=3,
                            query_examples=8, batch_size=4, checkpoint_every=1, device="cpu", **kw)


def test_real_protocol_checkpoint_and_evaluation_is_read_only(tmp_path):
    cfg = small_config()
    summary = run_experiment(cfg, tmp_path)
    assert summary["source"] == "real_synthetic"
    assert 0 <= summary["transfer"] <= 1
    model, saved = load_model(tmp_path / "checkpoint.pt")
    assert saved["next_index"] == cfg.train_steps + 2 * cfg.support_examples + 2
    before = {k: v.clone() for k, v in model.state_dict().items()}
    first = evaluate(model, TaskSpec(seed=91), 8, "cpu")
    second = evaluate(model, TaskSpec(seed=91), 8, "cpu")
    assert first["accuracy"] == second["accuracy"]
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    with np.load(tmp_path / "snapshot.npz", allow_pickle=False) as snap:
        assert snap["activity"].shape[0] == 16
        assert snap["recurrent"].shape == (16, 16)
    assert json.loads((tmp_path / "evaluation.json").read_text())["transfer"]


def test_stop_and_resume_matches_uninterrupted(tmp_path):
    cfg = small_config()
    full = tmp_path / "full"
    resumed = tmp_path / "resumed"
    run_experiment(cfg, full)
    atomic_json(resumed / "command.json", {"action": "stop"})
    run_experiment(cfg, resumed)
    assert json.loads((resumed / "status.json").read_text())["status"] == "stopped"
    atomic_json(resumed / "command.json", {"action": "run"})
    run_experiment(cfg, resumed, resume=True)
    model1, _ = load_model(full / "checkpoint.pt")
    model2, _ = load_model(resumed / "checkpoint.pt")
    assert all(torch.equal(v, model2.state_dict()[k]) for k, v in model1.state_dict().items())


def test_resume_rejects_changed_config(tmp_path):
    cfg = small_config()
    run_experiment(cfg, tmp_path)
    with pytest.raises(ValueError, match="configuración"):
        run_experiment(replace(cfg, hidden_size=20), tmp_path, resume=True)


@pytest.mark.parametrize("kind", ["frozen", "gru", "sgd"])
def test_comparators_complete(kind, tmp_path):
    assert run_experiment(small_config(model=kind), tmp_path)["model"] == kind


def test_config_rejects_unbounded_memory():
    with pytest.raises(ValueError):
        ExperimentConfig(hidden_size=10000).validate()
# Protocol 1 remains readable, but its historical erasure test is separate from
# protocol 2. Check that interruption cannot skip the legacy evaluation record.
def test_legacy_interruption_before_retention_row_recovers_results(tmp_path, monkeypatch):
    import arnp.runner as runner
    from arnp.config import ExperimentConfig
    from arnp.control import atomic_json, read_json
    cfg = ExperimentConfig(hidden_size=16, train_steps=1, batch_size=4,
                           support_examples=2, query_examples=8, device="cpu", checkpoint_every=1)
    original = runner._append_csv
    def crash(path, row, fields):
        if row.get("phase") == "retention_transfer":
            raise RuntimeError("simulated legacy interruption")
        return original(path, row, fields)
    monkeypatch.setattr(runner, "_append_csv", crash)
    import pytest
    with pytest.raises(RuntimeError, match="simulated legacy"):
        runner.run_experiment(cfg, tmp_path)
    monkeypatch.setattr(runner, "_append_csv", original)
    atomic_json(tmp_path / "command.json", {"action": "run"})
    runner.run_experiment(cfg, tmp_path, resume=True)
    assert "retention_transfer" in (tmp_path / "metrics.csv").read_text()
    assert read_json(tmp_path / "evaluation.json")["retention"]

