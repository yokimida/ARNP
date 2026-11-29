from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from arnp.config import ExperimentConfig
from arnp.control import atomic_json
from arnp.models import build_model
from arnp.runner import load_model, model_config, run_experiment
from arnp.study_runner import online_update, specs_for
from arnp.tasks import TaskSpec, sample_batch


def small(**kwargs):
    return ExperimentConfig(protocol_version=2, hidden_size=16, train_steps=2,
                            batch_size=4, support_examples=3, query_examples=8,
                            device="cpu", **kwargs)


def test_task_cue_identifies_rule_without_revealing_label():
    for rule, cue in [("bit0", -1), ("bit1", 1)]:
        for context in ("source", "transfer"):
            x, y = sample_batch(TaskSpec(rule, context, task_cue=True), 128, "test")
            assert (x[:, 10] == cue).all()
            assert len(y.unique()) == 2
            assert torch.equal(y, (x[:, int(rule[-1])] > 0).long())


def test_local_head_matches_conventional_gradient_head():
    cfg = small(recurrent_plasticity=False)
    local = build_model(model_config(cfg))
    conventional_cfg = replace(cfg, model="head_sgd")
    conventional = build_model(model_config(conventional_cfg))
    for index in range(12):
        x, y = sample_batch(specs_for(cfg)["target"], 1, "support", index)
        online_update(local, x, y, cfg)
        online_update(conventional, x, y, conventional_cfg)
    assert torch.allclose(local.readout.weight + local.readout_fast,
                          conventional.readout.weight, atol=2e-7)
    assert torch.allclose(local.readout.bias + local.bias_fast,
                          conventional.readout.bias, atol=2e-7)
    assert not local.recurrent_fast.any()


@pytest.mark.parametrize("kind", ["plastic", "head_sgd", "frozen", "sgd"])
def test_v2_persistence_and_measured_changes(tmp_path, kind):
    folder = tmp_path / kind
    cfg = small(model=kind)
    summary = run_experiment(cfg, folder)
    assert summary["reset_loss"] == summary["reload_loss"] == 0
    assert summary["after_support"] == summary["consolidate"]
    assert len(json.loads((folder / "evaluation.json").read_text())) == 18
    model, payload = load_model(folder / "checkpoint-fast.pt")
    if kind == "plastic":
        assert model.readout_fast.norm() > 0
        assert model.recurrent_fast.norm() > 0
    assert summary["connections"]["online_updates"] == (0 if kind == "frozen" else 6)
    if kind == "sgd":
        assert summary["connections"]["parameter_delta_norm"] > 0
        assert summary["connections"]["fast_norm"] is None
    branches = summary["consolidation_erase_branches"]
    if kind == "plastic":
        assert branches["1.0"]["target"] == summary["after_support"]["target"]["accuracy"]
    with np.load(folder / "snapshot.npz") as snapshot:
        assert snapshot["activity_phase"] == "final"
        assert snapshot["activity_step"] == payload["next_index"] + cfg.support_examples + 5


def test_checkpoint_regenerates_missing_results_after_interruption(tmp_path, monkeypatch):
    from arnp import study_runner
    reference_dir, crash_dir = tmp_path / "reference", tmp_path / "crash"
    cfg = small()
    reference = run_experiment(cfg, reference_dir)
    project = study_runner._project
    def fail_after_commit(folder, journal):
        if "reset:target" in journal["evaluations"]:
            raise RuntimeError("simulated projection crash")
        project(folder, journal)
    monkeypatch.setattr(study_runner, "_project", fail_after_commit)
    with pytest.raises(RuntimeError, match="simulated"):
        run_experiment(cfg, crash_dir)
    (crash_dir / "metrics.csv").unlink()
    (crash_dir / "evaluation.json").unlink()
    monkeypatch.setattr(study_runner, "_project", project)
    recovered = run_experiment(cfg, crash_dir, resume=True)
    assert recovered["final"] == reference["final"]
    assert json.loads((crash_dir / "evaluation.json").read_text()) == json.loads((reference_dir / "evaluation.json").read_text())
    a, _ = load_model(crash_dir / "checkpoint.pt")
    b, _ = load_model(reference_dir / "checkpoint.pt")
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


def test_stop_resume_and_code_mismatch(tmp_path, monkeypatch):
    from arnp import study_runner
    cfg = small()
    atomic_json(tmp_path / "command.json", {"action": "stop"})
    run_experiment(cfg, tmp_path)
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "stopped"
    monkeypatch.setattr(study_runner, "code_hash", lambda: "changed-code")
    with pytest.raises(ValueError, match="código cambió"):
        run_experiment(cfg, tmp_path, resume=True)


def test_gru_online_step_uses_full_episode_gradient():
    from arnp.runner import present
    cfg = small(model="sgd", delay=2, online_learning_rate=.03)
    a = build_model(model_config(cfg))
    b = build_model(model_config(cfg))
    x, y = sample_batch(specs_for(cfg)["target"], 1, "support")
    logits, _, _, _, _ = present(b, x, cfg.delay)
    expected = torch.autograd.grad(torch.nn.functional.cross_entropy(logits, y), tuple(b.parameters()))
    online_update(a, x, y, cfg)
    for updated, initial, grad in zip(a.parameters(), b.parameters(), expected):
        assert torch.allclose(updated, initial - .03 * grad, atol=1e-8)


def test_pause_then_stop_resume_matches_uninterrupted(tmp_path, monkeypatch):
    from arnp import study_runner
    cfg = small()
    reference = tmp_path / "reference"
    interrupted = tmp_path / "interrupted"
    run_experiment(cfg, reference)
    original = study_runner._project
    triggered = False
    def project(folder, journal):
        nonlocal triggered
        original(folder, journal)
        if journal["experiences"] and not triggered:
            triggered = True
            atomic_json(folder / "command.json", {"action": "pause"})
    def unpause(_):
        assert json.loads((interrupted / "status.json").read_text())["status"] == "paused"
        atomic_json(interrupted / "command.json", {"action": "stop"})
    monkeypatch.setattr(study_runner, "_project", project)
    monkeypatch.setattr(study_runner.time, "sleep", unpause)
    run_experiment(cfg, interrupted)
    assert json.loads((interrupted / "status.json").read_text())["status"] == "stopped"
    atomic_json(interrupted / "command.json", {"action": "run"})
    run_experiment(cfg, interrupted, resume=True)
    a, _ = load_model(reference / "checkpoint.pt")
    b, _ = load_model(interrupted / "checkpoint.pt")
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
