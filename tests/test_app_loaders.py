"""Unit and smoke tests for Phase 1-4 dashboard loaders and updated app.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from arnp import control, dashboard_data


APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")


def test_real_phase1_to_phase4_loaders_parse_cleanly():
    p1 = dashboard_data.load_phase1_data()
    p2 = dashboard_data.load_phase2_data()
    p3 = dashboard_data.load_phase3_data()
    p4 = dashboard_data.load_phase4_data()

    assert p1["available"] and len(p1["summary"]) == 30
    assert not p1["aggregate"].empty and "condition" in p1["aggregate"].columns

    assert p2["available"] and len(p2["b21_summary"]) == 30 and len(p2["b22_summary"]) == 40
    assert not p2["b21_aggregate"].empty and not p2["b22_aggregate"].empty

    assert p3["available"] and len(p3["b31_summary"]) == 162 and len(p3["b32_summary"]) == 150
    assert 2048 in set(p3["b31_aggregate"]["hidden_size"])
    assert "h3b_dale_power_law" in p3["b31_stats"]
    assert "h3c_target_support_transition" in p3["b32_stats"]

    assert p4["available"] and len(p4["b41_summary"]) == 70 and len(p4["b42b_summary"]) == 225
    assert "trainable_parameters" in p4["b42b_aggregate"].columns
    assert "param_ratio_vs_gru" in p4["b42b_aggregate"].columns
    assert "h4c_horizon_delta_l1_to_l3" in p4["b42b_stats"]


def test_verification_and_executive_summary_match_verified_artifacts():
    ver = dashboard_data.load_verification_summary()
    assert len(ver) == 4
    assert ver["available"].all()
    assert ver["all_passed"].all()
    assert list(ver["runs_verified"]) == [30, 70, 312, 245]
    assert int(ver.loc[ver["phase"] == "Fase 4", "tie_flips"].iloc[0]) == 0
    assert int(ver.loc[ver["phase"] == "Fase 4", "predictions_verified"].iloc[0]) == 188160

    exec_sum = dashboard_data.build_executive_summary()
    kpis = exec_sum["kpis"]
    assert exec_sum["totals"]["runs_verified"] == 30 + 70 + 312 + 245
    assert exec_sum["totals"]["all_available_passed"] is True
    assert len(exec_sum["evolution"]) == 4
    assert kpis["p1_arnp_ret"] == pytest.approx(0.9992, abs=0.002)
    assert kpis["p2_b22_owm_cl"] == pytest.approx(0.9113, abs=0.002)
    assert kpis["p3_b31_2048"] == pytest.approx(0.9370, abs=0.002)
    assert kpis["p3_b32_sharp"] is False
    assert kpis["p4_b42_1024_l3_cl"] == pytest.approx(0.9527, abs=0.002)
    assert kpis["p4_b42_1024_param_ratio"] == pytest.approx(0.3491, abs=0.005)


def test_loaders_degrade_gracefully_when_reports_missing_or_corrupt(tmp_path):
    empty = tmp_path / "empty_reports"
    empty.mkdir()
    (empty / "phase4_study").mkdir()
    (empty / "phase4_study" / "cpu_verification.json").write_text("{corrupt", encoding="utf-8")

    p1 = dashboard_data.load_phase1_data(empty)
    p2 = dashboard_data.load_phase2_data(empty)
    p3 = dashboard_data.load_phase3_data(empty)
    p4 = dashboard_data.load_phase4_data(empty)
    ver = dashboard_data.load_verification_summary(empty)
    exec_sum = dashboard_data.build_executive_summary(empty)

    assert not p1["available"] and not p2["available"] and not p3["available"] and not p4["available"]
    assert len(ver) == 4 and not ver["available"].any()
    assert exec_sum["totals"]["phases_available"] == 0
    assert exec_sum["totals"]["runs_verified"] == 0


def test_app_renders_all_five_tabs_and_phase34_sidebar_controls(monkeypatch, tmp_path):
    monkeypatch.setattr(control, "RUNS_ROOT", tmp_path / "runs")
    app = AppTest.from_file(APP_FILE)
    app.run(timeout=60)
    assert not app.exception
    assert len(app.tabs) == 5
    # CPU-safe width cap in sidebar
    width_slider = app.sidebar.select_slider[0]
    assert width_slider.value == 64
    assert max(int(opt) for opt in width_slider.options) <= 256
    # Verify executive KPIs rendered from real reports
    assert any(m.label == "Corridas verificadas en CPU" and m.value == "657" for m in app.metric)
    # Toggle Phase 3-4 controls in sidebar and confirm zero exceptions
    p34_toggle = next(cb for cb in app.sidebar.checkbox if cb.label == "Activar mecanismos de Fases 3–4")
    p34_toggle.set_value(True).run(timeout=60)
    assert not app.exception
    assert any(cb.label == "Compuertas dendríticas de bajo rango (R=16)" for cb in app.sidebar.checkbox)
    assert any(cb.label == "Clamp duro de Dale (W_rec ≥ 0)" for cb in app.sidebar.checkbox)


def test_app_renders_gracefully_with_missing_reports_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(control, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(dashboard_data, "REPORTS_ROOT", tmp_path / "no_reports")
    app = AppTest.from_file(APP_FILE)
    app.run(timeout=60)
    assert not app.exception
    assert len(app.tabs) == 5
