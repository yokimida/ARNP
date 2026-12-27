"""Phase 4 unit tests: bio-inspired dendritic gating, forward e-prop traces & mup invariance."""
from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from arnp.config import ExperimentConfig
from arnp.models import (
    ModelConfig,
    NeuroplasticNetwork,
    build_model,
    mup_adam_param_groups,
    mup_adamw_param_groups,
)
from arnp.phase3_diagnostics import spectral_radius
from arnp.phase4_diagnostics import measure_mup_gated_step_norms, observe_episode_owm
from arnp.runner import load_model, run_experiment
from arnp.study_runner import initial_input_column_norm, normalize_input_columns_
from arnp.tasks import DELAYED_INPUT_DIM, TaskSpec, batch_for_spec


torch.set_num_threads(2)


def test_dendritic_gating_retrocompatibility_and_config_validation():
    default_mcfg = ModelConfig()
    assert default_mcfg.dendritic_gating is False
    assert default_mcfg.dendritic_gate_rank == 16
    assert default_mcfg.online_credit == "1step"
    assert default_mcfg.gate_plasticity is False
    assert default_mcfg.gate_lr is None

    # Model with dendritic_gating=False has zero gate_* parameters/buffers.
    m_legacy = build_model(ModelConfig(hidden_size=32, seed=7))
    assert not any(k.startswith("gate_") for k in m_legacy.state_dict())

    # gate_plasticity without dendritic_gating must fail fast.
    with pytest.raises(ValueError):
        ModelConfig(dendritic_gating=False, gate_plasticity=True)

    # ExperimentConfig blocks Phase 4 flags below protocol_version=5.
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=4, rule="dmatch_01", target_rule="dmatch_23",
                         width_scaling="mup", dendritic_gating=True).validate()
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=4, rule="dmatch_01", target_rule="dmatch_23",
                         width_scaling="mup", online_credit="eprop").validate()

    cfg5 = ExperimentConfig(
        protocol_version=5, rule="dmatch_01", target_rule="dmatch_23", delay=2,
        hidden_size=256, width_scaling="mup", ei_balanced_timescales=True,
        dale_clamp=False, dendritic_gating=True, dendritic_gate_rank=16,
        online_credit="eprop", gate_plasticity=True, gate_lr=0.3,
    ).validate()
    assert cfg5.protocol_version == 5


def test_dendritic_gating_param_efficiency_bounds_and_spectral_stability():
    for h in (64, 256, 1024):
        m_dg = build_model(ModelConfig(
            kind="plastic", input_dim=DELAYED_INPUT_DIM, hidden_size=h, seed=909,
            width_scaling="mup", ei_balanced_timescales=True,
            dendritic_gating=True, dendritic_gate_rank=16,
        ))
        m_gru = build_model(ModelConfig(
            kind="sgd", input_dim=DELAYED_INPUT_DIM, hidden_size=h, seed=909,
            width_scaling="mup",
        ))
        assert isinstance(m_dg, NeuroplasticNetwork)
        p_dg = sum(p.numel() for p in m_dg.parameters())
        p_gru = sum(p.numel() for p in m_gru.parameters())
        assert p_dg / p_gru < (0.55 if h == 64 else 0.42)

        # Initial spectral radius matches mup stability band and gate bias is E/I balanced.
        rho = spectral_radius(m_dg.stable_recurrent())
        assert 0.55 <= rho <= 0.80
        g0 = torch.sigmoid(m_dg.gate_in.bias.detach())
        n_inh = max(1, round(h * 0.2))
        assert abs(float((g0[:-n_inh].mean() - g0[-n_inh:].mean()).item())) < 1e-4

        # Check mup_adam_param_groups scales gate_rec_down.weight by 1/s_H.
        groups = mup_adam_param_groups(m_dg, 0.005)
        scaled_ids = {id(p) for p in groups[1]["params"]}
        assert id(m_dg.readout.weight) in scaled_ids
        assert id(m_dg.gate_rec_down.weight) in scaled_ids
        assert id(m_dg.gate_rec_up.weight) not in scaled_ids
        assert math.isclose(groups[1]["lr"], 0.005 / (h / 64.0), rel_tol=1e-9)

    # Convex gating keeps h strictly inside [0, 1] even under extreme input amplitudes.
    m = build_model(ModelConfig(
        kind="plastic", input_dim=DELAYED_INPUT_DIM, hidden_size=32, seed=7,
        width_scaling="mup", ei_balanced_timescales=True, dendritic_gating=True,
    ))
    st = m.initial_state(4)
    with torch.no_grad():
        for _ in range(5):
            _, st = m(torch.randn(4, DELAYED_INPUT_DIM) * 50.0, st)
            assert float(st["h"].min().item()) >= 0.0
            assert float(st["h"].max().item()) <= 1.0 + 1e-6


def test_eprop_matches_exact_local_diagonal_autograd_over_multistep_sequence():
    """With cross-neuron coupling zeroed, diagonal forward e-prop equals exact 4-step BPTT."""
    torch.manual_seed(123)
    b, steps, d, h = 4, 4, 8, 12
    cfg = ModelConfig(
        kind="plastic", input_dim=d, hidden_size=h,
        plastic_lr=0.0, recurrent_plasticity=False, recurrence=True,
        input_plasticity=True, input_lr=1.0,
        gate_plasticity=True, gate_lr=1.0,
        owm_gamma=0.0, width_scaling="legacy",
        dendritic_gating=True, dendritic_gate_rank=4,
        online_credit="eprop", seed=123,
    )
    model = build_model(cfg)
    assert isinstance(model, NeuroplasticNetwork)
    # Zero cross-neuron couplings so h_t = (1-g_t) h_{t-1} + g_t phi(W_in x_t + b_in) is strictly diagonal.
    with torch.no_grad():
        model.connection_mask.zero_()
        model.memory_alpha.zero_()
        model.adaptation_alpha.zero_()
        model.gate_rec_up.weight.zero_()
        model.readout.weight.normal_(0.0, 0.5)
    seq = torch.randn(b, steps, d)
    y = torch.tensor([0, 1, 1, 0], dtype=torch.long)

    # Exact autograd gradient of -CE loss w.r.t. input_projection and gate_in over all 4 steps.
    state = model.initial_state(b)
    for tick in range(steps):
        logits_ag, state = model(seq[:, tick], state)
    loss_ag = F.cross_entropy(logits_ag, y)
    g_in_w, g_in_b, g_gw, g_gb = torch.autograd.grad(
        -loss_ag,
        (model.input_projection.weight, model.input_projection.bias,
         model.gate_in.weight, model.gate_in.bias),
    )

    # Forward-only e-prop via adapt_sequence (no autograd).
    logits_ep, _, _ = model.adapt_sequence(seq, y)
    assert torch.allclose(logits_ep, logits_ag.detach(), atol=1e-6)
    assert float(g_in_w.abs().max()) > 1e-3
    assert float(g_gw.abs().max()) > 1e-3
    assert torch.allclose(model.input_fast, g_in_w, atol=1e-5)
    assert torch.allclose(model.input_bias_fast, g_in_b, atol=1e-5)
    assert torch.allclose(model.gate_in_fast, g_gw, atol=1e-5)
    assert torch.allclose(model.gate_bias_fast, g_gb, atol=1e-5)


def test_eprop_preserves_cue_eligibility_across_closed_distractor_gates():
    """Closed gates g_t ~ 0 during distractors preserve cue eligibility trace e_in to t=T."""
    b, d, h = 4, 8, 16
    base_kwargs = dict(
        kind="plastic", input_dim=d, hidden_size=h,
        plastic_lr=0.0, recurrent_plasticity=False, recurrence=True,
        input_plasticity=True, input_lr=1.0,
        owm_gamma=0.0, width_scaling="legacy",
        dendritic_gating=True, dendritic_gate_rank=4,
        gate_plasticity=False, seed=42,
    )
    m_eprop = build_model(ModelConfig(**base_kwargs, online_credit="eprop"))
    m_1step = build_model(ModelConfig(**base_kwargs, online_credit="1step"))
    assert isinstance(m_eprop, NeuroplasticNetwork) and isinstance(m_1step, NeuroplasticNetwork)
    for m in (m_eprop, m_1step):
        with torch.no_grad():
            m.connection_mask.zero_()
            m.gate_rec_up.weight.zero_()
            m.readout.weight[0].fill_(-0.5)
            m.readout.weight[1].fill_(0.5)
            m.input_projection.bias.fill_(0.5)
            # Gate driven purely by coord 7 (role): open at +1 (cue), closed at 0 (distractor/query).
            m.gate_in.weight.zero_()
            m.gate_in.weight[:, 7].fill_(12.0)
            m.gate_in.bias.fill_(-6.0)

    # Sequence: cue at t=0 (role=+1, bits active), 2 distractors at t=1,2 (role=0), blank query t=3 (all zeros).
    seq = torch.zeros(b, 4, d)
    seq[:, 0, :4] = 1.0
    seq[:, 0, 7] = 1.0
    seq[:, 1:3, :4] = -1.0
    # Class 0 target creates large error against positive readout[1] > readout[0].
    y = torch.tensor([0, 0, 0, 0], dtype=torch.long)

    m_eprop.adapt_sequence(seq, y)
    m_1step.adapt_sequence(seq, y)

    # At t=3 frame is identically zero -> 1step produces zero update on input_fast[:, :4],
    # while eprop carries cue eligibility from t=0 across both closed distractor frames.
    assert float(m_1step.input_fast[:, :4].abs().max()) == 0.0
    assert float(m_eprop.input_fast[:, :4].abs().mean()) > 1e-2


@pytest.mark.parametrize("owm_gamma", [0.0, 50.0])
def test_mup_single_step_invariance_with_dendritic_gating_and_eprop(owm_gamma: float):
    """Delta drive_rec, Delta drive_in, Delta u_gate and Delta logits stay Theta(1) across H=64..1024."""
    results = [
        measure_mup_gated_step_norms(h, delay=1, seed=909, owm_gamma=owm_gamma, device="cpu")
        for h in (64, 256, 1024)
    ]
    for metric in ("rms_delta_drive_rec", "rms_delta_drive_in", "rms_delta_u_gate", "norm_delta_logits_out"):
        vals = [r[metric] for r in results]
        assert all(v > 0 and math.isfinite(v) for v in vals), f"Invalid {metric}: {vals}"
        ratio = max(vals) / min(vals)
        assert ratio < 3.5, f"mup drift in {metric} (gamma={owm_gamma}): {vals} (ratio={ratio:.2f})"


def test_joint_column_normalization_and_multistep_owm_and_gate_consolidation():
    m = build_model(ModelConfig(
        kind="plastic", input_dim=DELAYED_INPUT_DIM, hidden_size=64, seed=909,
        owm_gamma=50.0, width_scaling="mup", ei_balanced_timescales=True,
        input_plasticity=True, dendritic_gating=True, dendritic_gate_rank=16,
        gate_plasticity=True, gate_lr=0.4, online_credit="eprop", consolidation_rate=1.0,
    ))
    assert isinstance(m, NeuroplasticNetwork)
    target = initial_input_column_norm(m)
    with torch.no_grad():
        # Skew distractor columns in gate_in near zero and boost role column.
        m.gate_in.weight[:, :8].mul_(0.01)
        m.gate_in.weight[:, 14].mul_(5.0)
    normalize_input_columns_(m, target)
    joint_norms = torch.sqrt(
        m.input_projection.weight.square().sum(dim=0) + m.gate_in.weight.square().sum(dim=0)
    )
    assert torch.allclose(joint_norms, torch.full_like(joint_norms, target), atol=1e-5)
    # Distractor gate columns stay tiny while role stays strong.
    assert float(m.gate_in.weight.detach()[:, 14].norm().item()) > 10.0 * float(m.gate_in.weight.detach()[:, 0].norm().item())

    # Multi-step OWM covariance trace stays O(1) across delay=0 vs delay=3.
    traces = []
    for delay in (0, 3):
        m_owm = build_model(ModelConfig(
            kind="plastic", input_dim=DELAYED_INPUT_DIM, hidden_size=64, seed=909,
            owm_gamma=50.0, width_scaling="mup", ei_balanced_timescales=True,
            dendritic_gating=True, consolidation_rate=1.0,
        ))
        assert isinstance(m_owm, NeuroplasticNetwork)
        spec = TaskSpec(rule="dmatch_01", context="source", delay=delay, seed=909, task_cue=True)
        x, _ = batch_for_spec(spec, 128, split="train", offset=0)
        observe_episode_owm(m_owm, x, include_input=True)
        m_owm.consolidate()
        traces.append(float(torch.trace(m_owm.owm_rec_cov_cons).item()))
    assert 0.5 < traces[1] / traces[0] < 2.0

    # Gate fast buffers move to consolidated on consolidate() and clear on reset_fast().
    spec = TaskSpec(rule="dmatch_23", context="source", delay=1, seed=1909, task_cue=True)
    x, y = batch_for_spec(spec, 16, split="support", offset=0)
    m.adapt_sequence(x, y)
    assert float(m.gate_in_fast.abs().max()) > 0.0
    eff_before = (m.gate_in.weight + m.gate_in_fast + m.gate_in_consolidated).clone()
    m.consolidate()
    m.reset_fast()
    assert float(m.gate_in_fast.abs().max()) == 0.0
    assert float(m.gate_bias_fast.abs().max()) == 0.0
    assert float(m.gate_in_consolidated.abs().max()) > 0.0
    eff_after = m.gate_in.weight + m.gate_in_fast + m.gate_in_consolidated
    assert torch.allclose(eff_before, eff_after, atol=1e-6)


def test_decoupled_owm_in_gamma_input_only_colnorm_and_gate_wd():
    """Verify owm_in_gamma decoupling, input_only colnorm (ARNP-DG & GRU) and AdamW gate WD."""
    m = build_model(ModelConfig(
        kind="plastic", input_dim=DELAYED_INPUT_DIM, hidden_size=32, seed=909,
        owm_gamma=25.0, owm_in_gamma=2.0, width_scaling="mup", ei_balanced_timescales=True,
        input_plasticity=True, dendritic_gating=True, dendritic_gate_rank=8, consolidation_rate=1.0,
    ))
    assert isinstance(m, NeuroplasticNetwork)
    spec = TaskSpec(rule="dmatch_01", context="source", delay=1, seed=909, task_cue=True)
    x, _ = batch_for_spec(spec, 64, split="train", offset=0)
    observe_episode_owm(m, x, include_input=True)
    m.consolidate()
    expected_in = NeuroplasticNetwork._psd_projector(m.owm_in_cov_cons, 2.0)
    expected_rec = NeuroplasticNetwork._psd_projector(m.owm_rec_cov_cons, 25.0)
    assert torch.allclose(m.owm_in_projector, expected_in, atol=1e-6)
    assert torch.allclose(m.owm_rec_projector, expected_rec, atol=1e-6)
    # With owm_in_gamma=0.0, P_in stays identity while P_rec uses owm_gamma=25.0.
    m.config.owm_in_gamma = 0.0
    m._refresh_owm_projectors()
    assert torch.allclose(m.owm_in_projector, torch.eye(DELAYED_INPUT_DIM + 1), atol=1e-6)

    # AdamW groups put gate_in.weight under gate_weight_decay=0.15 and keep biases at 0.
    groups = mup_adamw_param_groups(m, lr=0.005, gate_weight_decay=0.15)
    wd_groups = [g for g in groups if g["weight_decay"] > 0]
    assert len(wd_groups) == 1 and len(wd_groups[0]["params"]) == 1
    assert wd_groups[0]["params"][0] is m.gate_in.weight
    assert math.isclose(wd_groups[0]["weight_decay"], 0.15)

    # input_only colnorm normalizes ONLY input_projection (ARNP-DG) and candidate block (GRU).
    gate_before = m.gate_in.weight.detach().clone()
    target_arnp = initial_input_column_norm(m, mode="input_only")
    normalize_input_columns_(m, target_arnp, mode="input_only")
    assert torch.equal(m.gate_in.weight.detach(), gate_before)
    assert torch.allclose(m.input_projection.weight.detach().norm(dim=0), torch.full((DELAYED_INPUT_DIM,), target_arnp), atol=1e-5)

    gru = build_model(ModelConfig(kind="sgd", input_dim=DELAYED_INPUT_DIM, hidden_size=32, seed=909, width_scaling="mup"))
    gates_before = gru.cell.weight_ih.detach()[:64].clone()
    target_gru = initial_input_column_norm(gru, mode="input_only")
    normalize_input_columns_(gru, target_gru, mode="input_only")
    assert torch.equal(gru.cell.weight_ih.detach()[:64], gates_before)
    assert torch.allclose(gru.cell.weight_ih.detach()[64:].norm(dim=0), torch.full((DELAYED_INPUT_DIM,), target_gru), atol=1e-5)


def test_run_v5_end_to_end_compact_checkpoint_and_cpu_reload(tmp_path):
    """End-to-end smoke test of protocol 5 (run_v5) for both ARNP-DG (eprop/1step) and GRU+replay."""
    for model_kind, extra in (
        ("plastic", dict(
            plastic_lr=1.2, recurrent_lr=6.0, input_lr=0.8,
            recurrent_plasticity=True, input_plasticity=True,
            owm_gamma=25.0, owm_in_gamma=2.0, dale_clamp=False,
            dendritic_gating=True, dendritic_gate_rank=8, online_credit="eprop",
        )),
        ("sgd", dict(
            online_learning_rate=0.5, replay_buffer_size=32,
            dendritic_gating=False, online_credit="1step",
        )),
    ):
        cfg = ExperimentConfig(
            protocol_version=5, study_role="final", device="cpu",
            model=model_kind, hidden_size=32, seed=101,
            rule="dmatch_01", target_rule="dmatch_23", delay=1,
            train_steps=4, batch_size=16, learning_rate=0.005,
            gate_weight_decay=0.15, colnorm_mode="input_only",
            support_examples=4, online_batch_size=8, query_examples=16,
            consolidation_rate=1.0, recurrent_rule="error_3factor",
            normalize_input_columns=True, width_scaling="mup",
            ei_balanced_timescales=True, **extra,
        ).validate()
        run_dir = tmp_path / f"v5_{model_kind}"
        summary = run_experiment(cfg, run_dir, resume=False)
        assert summary["protocol"] == "arnp-phase4-v1"
        assert summary["reset_loss"] == 0.0
        assert summary["reload_loss"] == 0.0
        assert "cl_mean_accuracy" in summary and "ood_gap" in summary
        reloaded, payload = load_model(run_dir / "checkpoint.pt", device="cpu")
        assert payload["compact"] is True
        assert payload["format_version"] == 5
        assert sum(p.numel() for p in reloaded.parameters() if p.requires_grad) == summary["trainable_parameters"]
        if model_kind == "plastic":
            assert "1.0" in summary["consolidation_erase_branches"]

