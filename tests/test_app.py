"""Smoke-test the local UI without launching an experiment worker."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from arnp import control
from arnp.config import ExperimentConfig


def test_empty_lab_renders_and_uses_small_default(monkeypatch, tmp_path):
    monkeypatch.setattr(control, "RUNS_ROOT", tmp_path / "runs")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.run(timeout=45)
    assert not app.exception
    assert app.title[0].value == "Plasticidad en funcionamiento"
    assert any("No hay corridas guardadas" in item.value for item in app.info)
    assert app.sidebar.select_slider[0].value == 64
    assert any(button.label == "Iniciar experimento" and not button.disabled for button in app.sidebar.button)


def test_saved_run_renders_and_exports_local_artifacts(monkeypatch, tmp_path):
    """A disposable fixture checks dashboard file formats, never real run data."""
    monkeypatch.setattr(control, "RUNS_ROOT", tmp_path / "runs")
    folder = control.run_path("test-fixture")
    control.atomic_json(folder / "config.json", ExperimentConfig(train_steps=10).to_dict())
    control.atomic_json(folder / "status.json", {"status": "completed", "step": 10, "total_steps": 10})
    control.atomic_json(folder / "summary.json", {"fixture": True})
    pd.DataFrame([
        dict(step=1, phase="train", loss=0.7, accuracy=0.5, fast_norm=0, consolidated_norm=0),
        dict(step=10, phase="train", loss=0.6, accuracy=0.6, fast_norm=0, consolidated_norm=0),
        dict(step=11, phase="support", loss=0.5, accuracy=0.7, fast_norm=0.1, consolidated_norm=0.05),
        dict(step=12, phase="retention", accuracy=0.65, retention=0.65, fast_norm=0, consolidated_norm=0.05),
        dict(step=13, phase="transfer", accuracy=0.6, transfer=0.6, fast_norm=0, consolidated_norm=0.05),
    ]).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame([dict(phase="support", index=0, target=1, prediction=1, correct=True, plastic_delta=0.1)]).to_csv(folder / "experiences.csv", index=False)
    np.savez(folder / "snapshot.npz", activity=np.zeros((8, 4)), recurrent=np.eye(8), recurrent_fast=np.zeros((8, 8)), readout_fast=np.zeros((2, 8)), readout_consolidated=np.ones((2, 8)) * 0.05)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.run(timeout=45)
    assert not app.exception
    assert len(app.tabs) == 5
    assert next(select for select in app.selectbox if select.label == "Experimento local").value == "test-fixture"
    assert any(metric.label == "Retención más reciente" and metric.value == "65.0%" for metric in app.metric)
    export = next(button for button in app.button if button.label == "Preparar exportación completa")
    export.click().run(timeout=45)
    assert not app.exception
    assert app.session_state["archive-test-fixture"][:2] == b"PK"


def test_checkpoint_is_actually_loaded_and_evaluated_on_click(monkeypatch, tmp_path):
    import torch

    from arnp.models import build_model
    from arnp.runner import model_config, save_checkpoint

    monkeypatch.setattr(control, "RUNS_ROOT", tmp_path / "runs")
    folder = control.run_path("checkpoint-fixture")
    config = ExperimentConfig(hidden_size=32, train_steps=10, query_examples=16)
    control.atomic_json(folder / "config.json", config.to_dict())
    control.atomic_json(folder / "status.json", {"status": "completed", "step": 10, "total_steps": 10})
    model = build_model(model_config(config), device="cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    save_checkpoint(folder, model, optimizer, config, next_index=0, elapsed=0, summary={})
    original_checkpoint = (folder / "checkpoint.pt").read_bytes()
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.run(timeout=45)
    assert not app.exception
    result_key = "checkpoint-evaluation-checkpoint-fixture-checkpoint.pt"
    assert result_key not in app.session_state
    evaluate = next(button for button in app.button if button.label == "Evaluar checkpoint guardado")
    assert not evaluate.disabled
    evaluate.click().run(timeout=45)
    assert not app.exception
    report = app.session_state[result_key]["report"]
    assert report["split"] == "test"
    assert report["device"] == "cpu"
    assert not report["adaptation_enabled"]
    assert report["examples_per_context"] == 16
    assert 0 <= report["measurements"]["contexto_inedito"]["accuracy"] <= 1
    assert np.isfinite(report["measurements"]["contexto_inedito"]["loss"])
    assert (folder / "checkpoint.pt").read_bytes() == original_checkpoint


def test_protocol_two_ui_labels_persistence_and_real_evaluation(monkeypatch, tmp_path):
    from arnp.runner import run_experiment
    monkeypatch.setattr(control, "RUNS_ROOT", tmp_path / "runs")
    folder = control.run_path("v2-fixture")
    cfg = ExperimentConfig(protocol_version=2, hidden_size=16, train_steps=2,
                           support_examples=2, batch_size=4, query_examples=8, device="cpu")
    measured = run_experiment(cfg, folder)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.run(timeout=45)
    assert not app.exception
    assert any("Protocolo 2" in item.value for item in app.markdown)
    assert any(metric.label == "Conservado al cargar" and metric.value == f"{measured['retention']:.1%}" for metric in app.metric)
    button = next(b for b in app.button if b.label == "Evaluar checkpoint guardado")
    button.click().run(timeout=45)
    assert not app.exception
    select = next(s for s in app.selectbox if s.label == "Checkpoint local de confianza")
    key = f"checkpoint-evaluation-v2-fixture-{select.value}"
    assert app.session_state[key]["report"]["measurements"]["contexto_original"]["accuracy"] == measured["baseline"]["target"]["accuracy"]
