import copy
import math

import pytest
import torch
from torch.nn import functional as F

from arnp.config import ExperimentConfig
from arnp.models import (
    ConventionalRecurrentNetwork,
    ModelConfig,
    NeuroplasticNetwork,
    build_model,
    mup_adam_param_groups,
    mup_sgd_param_scales,
)
from arnp.phase2_diagnostics import spectrum_diagnostics
from arnp.phase3_diagnostics import measure_mup_single_step_norms, spectral_radius
from arnp.runner import model_config, present, tensors
from arnp.study_runner import online_update
from arnp.tasks import (
    DELAYED_INPUT_DIM,
    DELAYED_MATCH_RULES,
    DELAYED_PARITY_RULES,
    SEQ_XOR8_INPUT_DIM,
    SEQ_XOR8_RULES,
    TaskSpec,
    delayed_temporal_batch,
    example_ids,
    rule_input_dim,
    seq_xor8_batch,
)


def test_mup_spectral_stability_and_ei_balanced_timescales():
    torch.set_num_threads(2)
    # Legacy scaling crosses spectral instability (> 1.0) at H >= 256 due to Dale parity mode,
    # whereas mup scaling keeps spectral radius strictly < 1.0 and O(1) up to H=1024.
    legacy_r = {}
    mup_r = {}
    for h in (64, 256, 512, 1024):
        m_leg = build_model(ModelConfig(hidden_size=h, seed=17, width_scaling="legacy"))
        m_mup = build_model(
            ModelConfig(hidden_size=h, seed=17, width_scaling="mup", ei_balanced_timescales=True)
        )
        assert isinstance(m_leg, NeuroplasticNetwork) and isinstance(m_mup, NeuroplasticNetwork)
        legacy_r[h] = spectral_radius(m_leg.stable_recurrent())
        mup_r[h] = spectral_radius(m_mup.stable_recurrent())
        # Balanced timescales give identical E and I mean activation_alpha.
        exc_mean = float(m_mup.activation_alpha[m_mup.source_sign > 0].mean().item())
        inh_mean = float(m_mup.activation_alpha[m_mup.source_sign < 0].mean().item())
        assert abs(exc_mean - inh_mean) < 1e-6

    assert legacy_r[64] < 1.0
    assert legacy_r[256] > 1.15
    assert legacy_r[1024] > 2.3
    for h in (64, 256, 512, 1024):
        assert 0.50 < mup_r[h] < 0.85
    # Reference width H=64 matches legacy spectral radius exactly.
    assert abs(mup_r[64] - legacy_r[64]) < 1e-6


def test_mup_single_step_update_invariance_64_vs_1024_with_and_without_owm():
    """Mandatory Check 1: verify O(1) invariance of Delta drive_rec, Delta drive_in, Delta logits_out
    between H=64 and H=1024 under identical mup hyperparameters, both without OWM and with active OWM,
    ensuring P_rec introduces no accidental 1/sqrt(s_H) or 1/s_H attenuation.
    """
    for gamma in (0.0, 50.0):
        n64 = measure_mup_single_step_norms(64, seed=909, owm_gamma=gamma, device="cpu")
        n256 = measure_mup_single_step_norms(256, seed=909, owm_gamma=gamma, device="cpu")
        n1024 = measure_mup_single_step_norms(1024, seed=909, owm_gamma=gamma, device="cpu")

        for key in (
            "rms_delta_drive_rec",
            "rms_delta_drive_in",
            "norm_delta_logits_out",
            "norm_delta_logits_rec",
            "norm_delta_logits_in",
        ):
            assert n64[key] > 0.0 and n1024[key] > 0.0
            ratio_1024 = n1024[key] / n64[key]
            ratio_256 = n256[key] / n64[key]
            # Across a 16x increase in H (where naive scaling drifts by 4x or 16x),
            # every mup quantity must stay tightly O(1) (within [0.45, 2.2]).
            assert 0.45 <= ratio_256 <= 2.2, f"gamma={gamma}, {key}: 256/64={ratio_256:.3f}"
            assert 0.45 <= ratio_1024 <= 2.2, f"gamma={gamma}, {key}: 1024/64={ratio_1024:.3f}"

    # Direct analytical check on P_rec: consolidating a fixed low-rank Task A subspace must leave
    # an orthogonal direction unattenuated (ratio ~ 1.0) at both H=64 and H=1024.
    ratios = []
    for h in (64, 1024):
        cfg = ModelConfig(
            hidden_size=h, input_dim=12, plastic_lr=0.2, recurrent_rule="error_3factor",
            recurrent_lr=1.0, inhibition=False, consolidation_rate=1.0,
            owm_gamma=200.0, width_scaling="mup", seed=13,
        )
        model = build_model(cfg)
        assert isinstance(model, NeuroplasticNetwork)
        with torch.no_grad():
            model.recurrent_raw.fill_(1.5)  # Keep interior to avoid Dale lower clamp.
        # Task A occupies the first 4 neurons; orthogonal Task B lives in the remaining neurons.
        h_a = torch.zeros(32, h)
        h_a[:, :4] = 1.0
        model.observe_owm(h_pre=h_a)
        model.consolidate()
        h_orth = torch.zeros(1, h)
        h_orth[:, 4:] = 0.5
        proj_h_orth = h_orth @ model.owm_rec_projector
        ratios.append(float(proj_h_orth.norm() / h_orth.norm()))
    assert abs(ratios[0] - 1.0) < 1e-5
    assert abs(ratios[1] - 1.0) < 1e-5


def test_cholesky_psd_projector_matches_eigh_and_handles_fallback():
    torch.manual_seed(42)
    # Exact float64 PSD covariance: Cholesky inverse matches eigh to machine precision (< 1e-12).
    a64 = torch.randn(64, 128, dtype=torch.float64)
    cov64 = (a64.T @ a64) / 64.0
    for gamma in (10.0, 50.0, 500.0):
        proj_chol = NeuroplasticNetwork._psd_projector(cov64, gamma)
        eigvals, eigvecs = torch.linalg.eigh(cov64)
        inv_diag = 1.0 / (1.0 + gamma * eigvals.clamp(min=0.0))
        proj_eigh = 0.5 * ((eigvecs * inv_diag.unsqueeze(0)) @ eigvecs.T + ((eigvecs * inv_diag.unsqueeze(0)) @ eigvecs.T).T)
        assert torch.allclose(proj_chol, proj_eigh, atol=1e-12)

    # Rank-deficient float32 covariance: matches clamped eigh up to amplified fp32 roundoff (< 2e-4).
    cov32 = cov64.to(torch.float32)
    for gamma in (10.0, 50.0, 500.0):
        proj_chol = NeuroplasticNetwork._psd_projector(cov32, gamma)
        sym = 0.5 * (cov32 + cov32.T).to(torch.float64)
        eigvals, eigvecs = torch.linalg.eigh(sym)
        inv_diag = 1.0 / (1.0 + gamma * eigvals.clamp(min=0.0))
        proj_eigh = ((eigvecs * inv_diag.unsqueeze(0)) @ eigvecs.T)
        proj_eigh = (0.5 * (proj_eigh + proj_eigh.T)).to(torch.float32)
        assert torch.allclose(proj_chol, proj_eigh, atol=2e-4)

    # Non-PSD adversarial matrix triggers safe eigh fallback without crashing.
    bad = torch.diag(torch.tensor([-5.0, 1.0, 2.0, 0.5]))
    proj_bad = NeuroplasticNetwork._psd_projector(bad, 10.0)
    assert torch.isfinite(proj_bad).all()
    assert torch.allclose(proj_bad, proj_bad.T, atol=1e-6)
    assert abs(float(proj_bad[0, 0].item()) - 1.0) < 1e-6


def test_mup_owm_eigenvalues_and_head_sgd_equivalence_including_bias():
    # OWM normalized covariance top eigenvalues stay O(1) across H=64 vs H=512.
    max_eigs = []
    for h in (64, 512):
        m = build_model(ModelConfig(
            hidden_size=h, input_dim=SEQ_XOR8_INPUT_DIM, owm_gamma=50.0,
            consolidation_rate=1.0, width_scaling="mup", ei_balanced_timescales=True, seed=7,
        ))
        assert isinstance(m, NeuroplasticNetwork)
        x, _ = seq_xor8_batch(TaskSpec(rule="xor8_01", seed=7, task_cue=True), 128, "train")
        with torch.no_grad():
            _, st, pre, _, _ = present(m, x)
        m.observe_owm(h_out=st["h"], h_pre=pre["h"])
        m.consolidate()
        max_eigs.append((
            spectrum_diagnostics(m.owm_out_cov_cons)["max_eigenvalue"],
            spectrum_diagnostics(m.owm_rec_cov_cons)["max_eigenvalue"],
        ))
    assert 0.65 <= max_eigs[1][0] / max_eigs[0][0] <= 1.5
    assert 0.65 <= max_eigs[1][1] / max_eigs[0][1] <= 1.5

    # head_sgd matches plastic local readout bit-for-bit in mup mode at H=256 (with and without OWM).
    for gamma in (0.0, 50.0):
        common = dict(
            protocol_version=4, hidden_size=256, rule="xor8_01", target_rule="xor8_23",
            plastic_lr=0.4, online_learning_rate=0.4, consolidation_rate=1.0,
            recurrent_plasticity=False, input_plasticity=False, owm_gamma=gamma,
            width_scaling="mup", ei_balanced_timescales=True, seed=29,
        )
        cfg_local = ExperimentConfig(model="plastic", **common).validate()
        cfg_head = ExperimentConfig(model="head_sgd", **common).validate()
        local = build_model(model_config(cfg_local))
        head = build_model(model_config(cfg_head))
        assert isinstance(local, NeuroplasticNetwork) and isinstance(head, NeuroplasticNetwork)
        if gamma > 0:
            x_a, _ = seq_xor8_batch(TaskSpec(rule="xor8_01", seed=29, task_cue=True), 64, "train")
            with torch.no_grad():
                _, st_l, _, _, _ = present(local, x_a)
                _, st_h, _, _, _ = present(head, x_a)
            local.observe_owm(h_out=st_l["h"])
            head.observe_owm(h_out=st_h["h"])
            local.consolidate()
            head.consolidate()
        for step in range(4):
            x_b, y_b = seq_xor8_batch(TaskSpec(rule="xor8_23", seed=1029, task_cue=True), 16, "support", step * 16)
            online_update(local, x_b, y_b, cfg_local)
            online_update(head, x_b, y_b, cfg_head)
        assert torch.allclose(
            local.readout.weight + local.readout_fast + local.readout_consolidated,
            head.readout.weight,
            atol=1e-5,
        )
        assert torch.allclose(
            local.readout.bias + local.bias_fast + local.bias_consolidated,
            head.readout.bias,
            atol=1e-5,
        )


def test_conditional_owm_allocation_and_legacy_retrocompatibility():
    # Legacy mode allocates all OWM buffers even when owm_gamma=0 (Phase 1/2 compatibility).
    m_leg = build_model(ModelConfig(hidden_size=64, owm_gamma=0.0, width_scaling="legacy"))
    assert isinstance(m_leg, NeuroplasticNetwork) and m_leg.owm_allocated
    assert "owm_out_projector" in m_leg.state_dict()

    # mup mode with owm_gamma=0 omits OWM matrices, cutting buffer footprint by >50%.
    m_mup_no = build_model(ModelConfig(hidden_size=256, owm_gamma=0.0, width_scaling="mup"))
    m_mup_yes = build_model(ModelConfig(hidden_size=256, owm_gamma=50.0, width_scaling="mup"))
    assert isinstance(m_mup_no, NeuroplasticNetwork) and isinstance(m_mup_yes, NeuroplasticNetwork)
    assert not m_mup_no.owm_allocated and m_mup_yes.owm_allocated
    buf_no = sum(b.numel() for b in m_mup_no.buffers())
    buf_yes = sum(b.numel() for b in m_mup_yes.buffers())
    assert buf_no < 0.45 * buf_yes

    # Non-OWM mup model still runs adapt/consolidate/reset_fast cleanly.
    x, y = seq_xor8_batch(TaskSpec(rule="xor8_01", seed=5, task_cue=True), 8, "support")
    m_20 = build_model(ModelConfig(hidden_size=32, input_dim=20, owm_gamma=0.0, width_scaling="mup"))
    assert isinstance(m_20, NeuroplasticNetwork)
    _, _, pre, frame, _ = present(m_20, x)
    m_20.adapt(frame, y, pre)
    m_20.consolidate()
    m_20.reset_fast()
    assert m_20.readout_consolidated.norm() > 0


def test_mup_adam_and_gru_scales():
    arnp = build_model(ModelConfig(kind="plastic", hidden_size=256, width_scaling="mup"))
    groups = mup_adam_param_groups(arnp, lr=0.004)
    assert len(groups) == 2
    assert math.isclose(groups[0]["lr"], 0.004)
    assert math.isclose(groups[1]["lr"], 0.001)  # 0.004 / (256/64)

    gru = build_model(ModelConfig(kind="sgd", input_dim=20, hidden_size=256, width_scaling="mup"))
    assert isinstance(gru, ConventionalRecurrentNetwork)
    g_groups = mup_adam_param_groups(gru, lr=0.004)
    assert len(g_groups) == 2
    assert math.isclose(g_groups[1]["lr"], 0.001)
    scales = mup_sgd_param_scales(gru)
    assert math.isclose(scales["readout.weight"], 0.25)
    assert math.isclose(scales["readout.bias"], 1.0)
    assert math.isclose(scales["cell.weight_hh"], 1.0)
    assert math.isclose(scales["cell.weight_ih"], 4.0 / (20.0 / 12.0))


def test_phase3_tasks_walsh_orthogonality_labels_and_protocol4_validation():
    # Battery 3.1: 8 pairwise XOR rules with Walsh cues of exact pairwise dot product -1.
    cues = []
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7)]
    for rule, (ia, ib) in zip(SEQ_XOR8_RULES, pairs):
        assert rule_input_dim(rule) == SEQ_XOR8_INPUT_DIM
        spec = TaskSpec(rule=rule, context="source", seed=17, task_cue=True)
        seq, y = seq_xor8_batch(spec, 64, "train")
        assert seq.shape == (64, 2, 20)
        cues.append(seq[0, 0, 12:19])
        expected = ((seq[:, 0, ia] > 0) ^ (seq[:, 0, ib] > 0)).long()
        assert torch.equal(y, expected)
        sliced, sliced_y = seq_xor8_batch(spec, 16, "train", offset=24)
        assert torch.equal(seq[24:40], sliced) and torch.equal(y[24:40], sliced_y)
        tr_seq, _ = seq_xor8_batch(TaskSpec(rule=rule, context="transfer", seed=17, task_cue=True), 32, "test")
        assert torch.all(tr_seq[:, :, 8:12] >= 0.5) and torch.all(tr_seq[:, :, 8:12] <= 1.0)
        assert torch.equal(tr_seq[0, 0, 12:19], seq[0, 0, 12:19])
    for i in range(len(cues)):
        for j in range(i + 1, len(cues)):
            assert float(torch.dot(cues[i], cues[j]).item()) == -1.0

    # Battery 3.2: delayed match and 3rd-order delayed parity with active distractors.
    for rule in DELAYED_MATCH_RULES + DELAYED_PARITY_RULES:
        assert rule_input_dim(rule) == DELAYED_INPUT_DIM
        spec0 = TaskSpec(rule=rule, context="source", delay=0, seed=23, task_cue=True)
        spec2 = TaskSpec(rule=rule, context="source", delay=2, seed=23, task_cue=True)
        seq0, y0 = delayed_temporal_batch(spec0, 64, "train")
        seq2, y2 = delayed_temporal_batch(spec2, 64, "train")
        assert seq0.shape == (64, 2, 16) and seq2.shape == (64, 4, 16)
        assert torch.equal(seq2[:, 0], seq0[:, 0])
        assert torch.equal(seq2[:, -1], seq0[:, -1])
        assert torch.equal(y2, y0)
        assert torch.all(seq2[:, 0, 14] == 1.0)
        assert torch.all(seq2[:, 1:3, 14] == 0.0)
        assert torch.all(seq2[:, -1, 14] == -1.0)
        # Distractors are active binary frames, not blank zeros.
        assert set(seq2[:, 1, :8].unique().tolist()) == {-1.0, 1.0}
        if rule == "dparity_012":
            expected = (((seq2[:, 0, 0] > 0) ^ (seq2[:, 0, 1] > 0)) == (seq2[:, -1, 2] > 0)).long()
            assert torch.equal(y2, expected)
        elif rule == "dparity_345":
            expected = (((seq2[:, 0, 3] > 0) ^ (seq2[:, 0, 4] > 0)) == (seq2[:, -1, 5] > 0)).long()
            assert torch.equal(y2, expected)
        sup, _ = delayed_temporal_batch(spec2, 64, "support")
        val, _ = delayed_temporal_batch(spec2, 64, "validation")
        assert set(sup[:, 0, 15].tolist()).isdisjoint(val[:, 0, 15].tolist())
        assert set(example_ids(spec2, 64, "support")).isdisjoint(example_ids(spec2, 64, "test"))

    # Protocol 4 validation accepts H=2048 and mup; Protocol 3 rejects them.
    cfg4 = ExperimentConfig(
        protocol_version=4, hidden_size=2048, rule="dparity_012", target_rule="dparity_345",
        width_scaling="mup", ei_balanced_timescales=True, recurrent_rule="error_3factor",
        owm_gamma=50.0,
    ).validate()
    assert cfg4.hidden_size == 2048
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=3, hidden_size=512).validate()
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=3, width_scaling="mup").validate()
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=4, rule="xor8_01", target_rule="dparity_345").validate()
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=3, dale_clamp=False).validate()
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=3, chain_rules="bit0,bit1").validate()


def test_dale_clamp_ablation_and_clamp_fractions():
    seq, y = seq_xor8_batch(TaskSpec(rule="xor8_23", seed=11, task_cue=True), 16, "support")
    m_clamped = build_model(ModelConfig(
        hidden_size=32, input_dim=SEQ_XOR8_INPUT_DIM, plastic_lr=0.5,
        recurrent_rule="error_3factor", recurrent_lr=5.0,
        width_scaling="mup", ei_balanced_timescales=True, dale_clamp=True, seed=11,
    ))
    m_free = build_model(ModelConfig(
        hidden_size=32, input_dim=SEQ_XOR8_INPUT_DIM, plastic_lr=0.5,
        recurrent_rule="error_3factor", recurrent_lr=5.0,
        width_scaling="mup", ei_balanced_timescales=True, dale_clamp=False, seed=11,
    ))
    assert isinstance(m_clamped, NeuroplasticNetwork) and isinstance(m_free, NeuroplasticNetwork)
    for _ in range(5):
        with torch.no_grad():
            _, _, pre_c, frame_c, _ = present(m_clamped, seq)
            _, _, pre_f, frame_f, _ = present(m_free, seq)
        m_clamped.adapt(frame_c, y, pre_c)
        m_free.adapt(frame_f, y, pre_f)
    eff_c = m_clamped.effective_recurrent()
    eff_f = m_free.effective_recurrent()
    assert torch.all(eff_c * m_clamped.source_sign >= 0)
    assert torch.all(eff_c[m_clamped.connection_mask == 0] == 0)
    assert torch.all(eff_f[m_free.connection_mask == 0] == 0)
    # Unclamped model allows sign crossings relative to source_sign while respecting connection_mask.
    fracs_c = m_clamped.recurrent_clamp_fractions()
    fracs_f = m_free.recurrent_clamp_fractions()
    assert 0.0 <= fracs_c["hit_zero_fraction"] <= 1.0
    assert fracs_f["hit_zero_fraction"] > 0.0
    assert fracs_c["hit_upper_fraction"] == 0.0


@pytest.mark.parametrize("variant", ["chain_nodale", "chain_gru_replay", "twotask_nodale"])
def test_v4_end_to_end_compact_checkpoint_and_resume(tmp_path, variant):
    import json
    from arnp.control import atomic_json
    from arnp.runner import load_model, run_experiment

    if variant == "chain_nodale":
        cfg = ExperimentConfig(
            protocol_version=4, model="plastic", hidden_size=16, seed=7, device="cpu",
            rule="xor8_01", target_rule="xor8_45", chain_rules="xor8_01,xor8_23,xor8_45",
            train_steps=3, batch_size=8, support_examples=3, online_batch_size=4,
            query_examples=8, consolidation_rate=1.0, recurrent_rule="error_3factor",
            plastic_lr=0.4, recurrent_lr=2.0, owm_gamma=50.0,
            normalize_input_columns=True, width_scaling="mup",
            ei_balanced_timescales=True, dale_clamp=False,
        )
    elif variant == "chain_gru_replay":
        cfg = ExperimentConfig(
            protocol_version=4, model="sgd", hidden_size=16, seed=7, device="cpu",
            rule="xor8_01", target_rule="xor8_45", chain_rules="xor8_01,xor8_23,xor8_45",
            train_steps=3, batch_size=8, support_examples=3, online_batch_size=4,
            query_examples=8, online_learning_rate=0.2, replay_buffer_size=12,
            normalize_input_columns=True, width_scaling="mup",
        )
    else:
        cfg = ExperimentConfig(
            protocol_version=4, model="plastic", hidden_size=16, seed=7, device="cpu",
            rule="dmatch_01", target_rule="dmatch_23", delay=0,
            train_steps=3, batch_size=8, support_examples=3, online_batch_size=4,
            query_examples=8, consolidation_rate=1.0, recurrent_rule="error_3factor",
            plastic_lr=0.4, recurrent_lr=1.5, input_plasticity=True, input_lr=0.4,
            owm_gamma=50.0, normalize_input_columns=True, width_scaling="mup",
            ei_balanced_timescales=True, dale_clamp=False,
        )

    ref_dir = tmp_path / f"{variant}_ref"
    summary = run_experiment(cfg, ref_dir)
    assert summary["reset_loss"] == 0.0
    assert summary["reload_loss"] == 0.0
    model, payload = load_model(ref_dir / "checkpoint.pt", device="cpu")
    assert payload["compact"] is True
    assert "optimizer" not in payload
    evals = json.loads((ref_dir / "evaluation.json").read_text(encoding="utf-8"))
    if variant.startswith("chain_"):
        assert len(summary["final_task_accuracies"]) == 3
        assert "final:task_2:source" in evals and "final:task_2:transfer" in evals
    else:
        assert "cl_mean_accuracy" in summary
        assert summary["consolidation_erase_branches"]["1.0"]["target"] == summary["after_support"]["target"]["accuracy"]

    # Stop early and resume must match uninterrupted checkpoint weights bit-for-bit.
    res_dir = tmp_path / f"{variant}_res"
    atomic_json(res_dir / "command.json", {"action": "stop"})
    run_experiment(cfg, res_dir)
    assert json.loads((res_dir / "status.json").read_text(encoding="utf-8"))["status"] == "stopped"
    atomic_json(res_dir / "command.json", {"action": "run"})
    run_experiment(cfg, res_dir, resume=True)
    m_res, _ = load_model(res_dir / "checkpoint.pt", device="cpu")
    assert all(torch.equal(v, m_res.state_dict()[k]) for k, v in model.state_dict().items())


def test_phase3_reporting_scaling_and_transition_stats():
    from arnp.phase3_reporting import fit_power_law_decay, spearman_rho, transition_vs_linear_test

    assert math.isclose(spearman_rho([64, 128, 256, 512, 1024], [0.6, 0.7, 0.8, 0.85, 0.93]), 1.0)
    pl = fit_power_law_decay([64, 128, 256, 512, 1024], [1.0, 0.5 ** 0.5, 0.25 ** 0.5, 0.125 ** 0.5, 0.0625 ** 0.5])
    assert abs(pl["beta"] - 0.5) < 1e-6 and pl["r2"] > 0.999

    # Sharp step transition between 256 -> 512 across 5 seeds must be detected as sharp transition.
    step_pts = []
    for w, base in [(64, 0.51), (128, 0.52), (256, 0.53), (512, 0.93), (1024, 0.96)]:
        for s_off in (-0.01, -0.005, 0.0, 0.005, 0.01):
            step_pts.append((w, base + s_off))
    step_res = transition_vs_linear_test(step_pts)
    assert step_res["sharp_transition_confirmed"] is True
    assert step_res["max_doubling_step"] == "256->512"

    # Smooth linear-in-log2(H) ramp must NOT be falsely classified as a sharp transition.
    lin_pts = []
    for w, base in [(64, 0.55), (128, 0.65), (256, 0.75), (512, 0.85), (1024, 0.95)]:
        for s_off in (-0.01, -0.005, 0.0, 0.005, 0.01):
            lin_pts.append((w, base + s_off))
    lin_res = transition_vs_linear_test(lin_pts)
    assert lin_res["sharp_transition_confirmed"] is False

