import copy

import pytest
import torch
from torch.nn import functional as F

from arnp.config import ExperimentConfig
from arnp.models import ModelConfig, NeuroplasticNetwork, build_model
from arnp.phase2_diagnostics import fit_linear_oracle, spectrum_diagnostics, subspace_selectivity
from arnp.runner import present, tensors
from arnp.tasks import TEMPORAL_RULES, TaskSpec, example_ids, sample_batch, temporal_match_batch


def test_temporal_match_batch_structure_and_disjoint_splits():
    for rule, cue_val, idx_a, idx_b in [("match_01", -1.0, 0, 1), ("match_23", 1.0, 2, 3)]:
        spec_src = TaskSpec(rule=rule, context="source", delay=0, seed=17, task_cue=True)
        seq, y = temporal_match_batch(spec_src, 64, "train")
        assert seq.shape == (64, 2, 12)
        assert y.shape == (64,)
        assert set(seq[:, 0, :4].unique().tolist()) == {-1.0, 1.0}
        assert set(seq[:, 1, :4].unique().tolist()) == {-1.0, 1.0}
        # Independent frames u and v.
        assert not torch.equal(seq[:, 0, :4], seq[:, 1, :4])
        # Context nuisances in coords 4:7, public task_cue in coords 7:10, role marker in coord 10.
        assert torch.all(seq[:, :, 4:7] >= -0.25) and torch.all(seq[:, :, 4:7] <= 0.25)
        assert torch.all(seq[:, :, 7:10] == cue_val)
        assert torch.all(seq[:, 0, 10] == 1.0)
        assert torch.all(seq[:, 1, 10] == -1.0)
        assert torch.equal(seq[:, 0, 11], seq[:, 1, 11])
        expected = ((seq[:, 0, idx_a] > 0) == (seq[:, 1, idx_b] > 0)).long()
        assert torch.equal(y, expected)

        # Slice consistency and delay invariance for cue/query frames.
        sliced_seq, sliced_y = temporal_match_batch(spec_src, 16, "train", offset=32)
        assert torch.equal(seq[32:48], sliced_seq)
        assert torch.equal(y[32:48], sliced_y)

        delayed_seq, delayed_y = temporal_match_batch(
            TaskSpec(rule=rule, context="source", delay=2, seed=17, task_cue=True), 64, "train"
        )
        assert delayed_seq.shape == (64, 4, 12)
        assert torch.equal(delayed_seq[:, 0], seq[:, 0])
        assert torch.equal(delayed_seq[:, -1], seq[:, -1])
        assert torch.all(delayed_seq[:, 1:3, 10] == 0.0)
        assert torch.equal(delayed_y, y)

        # Transfer covariate shift on coords 4:7 and disjoint split identities.
        spec_tr = TaskSpec(rule=rule, context="transfer", delay=0, seed=17, task_cue=True)
        tr_seq, _ = temporal_match_batch(spec_tr, 64, "test")
        assert torch.all(tr_seq[:, :, 4:7] >= 0.5) and torch.all(tr_seq[:, :, 4:7] <= 1.0)
        assert torch.all(tr_seq[:, :, 7:10] == cue_val)
        sup_seq, _ = temporal_match_batch(spec_src, 64, "support")
        val_seq, _ = temporal_match_batch(spec_src, 64, "validation")
        assert set(sup_seq[:, 0, 11].tolist()).isdisjoint(val_seq[:, 0, 11].tolist())
        assert set(example_ids(spec_src, 64, "support")).isdisjoint(example_ids(spec_src, 64, "test"))

    # Static sample_batch rejects temporal rules.
    with pytest.raises(ValueError):
        sample_batch(TaskSpec(rule="match_01"), 4)


def test_error_3factor_per_neuron_ema_nonzero_at_batch1():
    cfg = ModelConfig(
        hidden_size=16, plastic_lr=0.2, recurrent_rule="error_3factor",
        recurrent_lr=0.2, pre_ema_decay=0.1, seed=11,
    )
    model = build_model(cfg)
    assert isinstance(model, NeuroplasticNetwork)
    seq, y = temporal_match_batch(TaskSpec(rule="match_23", seed=11, task_cue=True), 8, "support")

    # Verify forward() never mutates pre_ema or pre_ema_steps.
    before_ema = model.pre_ema.clone()
    before_steps = model.pre_ema_steps.clone()
    with torch.no_grad():
        _, _, _, _, _ = present(model, seq[:1])
    assert torch.equal(model.pre_ema, before_ema)
    assert torch.equal(model.pre_ema_steps, before_steps)

    # B=1 sequential adaptation: neither step 1 nor subsequent steps collapse to zero.
    norms = []
    for i in range(6):
        with torch.no_grad():
            _, _, pre_state, frame, _ = present(model, seq[i : i + 1])
        prev_fast = model.recurrent_fast.clone()
        model.adapt(frame, y[i : i + 1], pre_state)
        norms.append(float((model.recurrent_fast - prev_fast).norm()))
    assert norms[0] > 0.0
    assert sum(n > 0.0 for n in norms) >= 5
    assert int(model.pre_ema_steps.item()) == 6
    assert model.pre_ema.abs().sum() > 0.0

    # EMA buffers persist across state_dict save/load.
    restored = build_model(cfg)
    restored.load_state_dict(copy.deepcopy(model.state_dict()))
    assert torch.equal(model.pre_ema, restored.pre_ema)
    assert torch.equal(model.pre_ema_steps, restored.pre_ema_steps)


def test_error_3factor_matches_1step_symmetric_projection():
    # Use inhibition=False and positive pre-existing weights so interior entries avoid Dale clamp.
    cfg = ModelConfig(
        hidden_size=16, plastic_lr=0.1, recurrent_rule="error_3factor",
        recurrent_lr=0.05, inhibition=False, pre_ema_decay=0.2, seed=23,
    )
    model = build_model(cfg)
    assert isinstance(model, NeuroplasticNetwork)
    with torch.no_grad():
        # Push stable weights into interior (0.5) so small positive/negative updates are unclipped.
        model.recurrent_raw.fill_(1.5)
        model.readout.weight.normal_(0.0, 0.3)

    seq, y = temporal_match_batch(TaskSpec(rule="match_23", seed=23, task_cue=True), 4, "support")
    with torch.no_grad():
        _, _, pre_state, frame, _ = present(model, seq)
        w_out_before = (model.readout.weight + model.readout_fast + model.readout_consolidated).clone()
        logits, _, drive = model._forward_with_drive(frame, pre_state)
        error = F.one_hot(y, 2).to(logits.dtype) - logits.softmax(-1)
        phi_prime = (drive > 0).to(logits.dtype) * (1.0 - torch.tanh(drive).square())
        delta_post = (error @ w_out_before) * model.activation_alpha * phi_prime
        # Step 1 has pre_ema_steps == 0, so prior_mean == 0 and pre_centered == pre_state["h"].
        expected_rec_delta = 0.05 * (delta_post.T @ pre_state["h"]) / seq.shape[0]

    model.adapt(frame, y, pre_state)
    assert torch.allclose(model.recurrent_fast, expected_rec_delta, atol=1e-6)


def test_error_3factor_dale_constraints_and_stops_at_zero_error():
    cfg = ModelConfig(
        hidden_size=16, plastic_lr=0.5, recurrent_rule="error_3factor",
        recurrent_lr=0.5, inhibition=True, seed=31,
    )
    model = build_model(cfg)
    assert isinstance(model, NeuroplasticNetwork)
    seq, y = temporal_match_batch(TaskSpec(rule="match_01", seed=31, task_cue=True), 8, "support")
    for i in range(8):
        with torch.no_grad():
            _, _, pre_state, frame, _ = present(model, seq[i : i + 1])
        model.adapt(frame, y[i : i + 1], pre_state)
    eff = model.effective_recurrent()
    assert torch.all(eff * model.source_sign >= 0)
    assert torch.all(eff[model.connection_mask == 0] == 0)

    # Drive logits to near-certainty on a single example -> error ~ 0 -> recurrent update ~ 0.
    with torch.no_grad():
        model.readout.bias.zero_()
        model.bias_fast.zero_()
        model.bias_consolidated.zero_()
        target_class = int(y[0].item())
        model.readout.bias[target_class] = 30.0
        model.readout.bias[1 - target_class] = -30.0
        _, _, pre_state, frame, _ = present(model, seq[:1])
    before = model.recurrent_fast.clone()
    model.adapt(frame, y[:1], pre_state)
    assert float((model.recurrent_fast - before).abs().max()) < 1e-6


def test_owm_mean_covariance_invariant_to_step_count():
    cfg = ModelConfig(hidden_size=16, consolidation_rate=1.0, owm_gamma=50.0, seed=5)
    m_small = build_model(cfg)
    m_large = build_model(cfg)
    assert isinstance(m_small, NeuroplasticNetwork) and isinstance(m_large, NeuroplasticNetwork)

    seq, _ = temporal_match_batch(TaskSpec(rule="match_01", seed=5, task_cue=True), 32, "train")
    with torch.no_grad():
        _, state, pre_state, _, _ = present(m_small, seq)
        h_out, h_pre = state["h"], pre_state["h"]

    # Observe once (N=32) vs 8 repetitions of the exact same distribution (N=256).
    m_small.observe_owm(h_out, h_pre)
    for _ in range(8):
        m_large.observe_owm(h_out, h_pre)
    m_small.consolidate()
    m_large.consolidate()

    assert torch.allclose(m_small.owm_out_cov_cons, m_large.owm_out_cov_cons, atol=1e-6)
    assert torch.allclose(m_small.owm_rec_cov_cons, m_large.owm_rec_cov_cons, atol=1e-6)
    assert torch.allclose(m_small.owm_out_projector, m_large.owm_out_projector, atol=1e-6)
    assert torch.allclose(m_small.owm_rec_projector, m_large.owm_rec_projector, atol=1e-6)
    # Consolidation with rate=1.0 resets fast accumulators so a repeat consolidate is idempotent.
    assert float(m_small.owm_out_cov_count.item()) == 0.0
    before = m_small.owm_out_cov_cons.clone()
    m_small.consolidate()
    assert torch.equal(before, m_small.owm_out_cov_cons)


def test_owm_augmented_bias_orthogonality_and_reset_fast():
    cfg = ModelConfig(
        hidden_size=16, plastic_lr=0.5, consolidation_rate=1.0,
        recurrent_plasticity=False, owm_gamma=5000.0, seed=13,
    )
    model = build_model(cfg)
    assert isinstance(model, NeuroplasticNetwork)

    # Consolidate a low-rank Task A subspace (with bias augmented).
    torch.manual_seed(0)
    h_a = torch.zeros(32, 16)
    h_a[:, :4] = torch.rand(32, 4)
    model.observe_owm(h_a)
    model.consolidate()
    assert model.owm_out_projector.shape == (17, 17)

    # Measure logits on Task A (including bias!) before and after adapting on an orthogonal feature.
    h_a_test = torch.zeros(16, 16)
    h_a_test[:, :4] = torch.rand(16, 4)
    w_before = (model.readout.weight + model.readout_fast + model.readout_consolidated).clone()
    b_before = (model.readout.bias + model.bias_fast + model.bias_consolidated).clone()
    logits_a_before = F.linear(h_a_test, w_before, b_before)

    # Run a readout adapt step on arbitrary real input; OWM must suppress logit drift on Task A
    # (weight AND bias jointly) relative to an orthogonal feature vector.
    x_new, y_new = sample_batch(TaskSpec(rule="bit1", seed=13, task_cue=True), 16, "support")
    model.adapt(x_new, y_new, model.initial_state(16))
    with torch.no_grad():
        w_after = model.readout.weight + model.readout_fast + model.readout_consolidated
        b_after = model.readout.bias + model.bias_fast + model.bias_consolidated
        logits_a_after = F.linear(h_a_test, w_after, b_after)
        drift_a = float((logits_a_after - logits_a_before).abs().max())
        # Compare with an orthogonal direction in coords 8:12 (zero bias shift delta).
        h_orth = torch.zeros(16, 16)
        h_orth[:, 8:12] = 1.0
        drift_orth = float(F.linear(h_orth, w_after - w_before).abs().max())
    assert drift_a < 1e-2
    assert drift_a < drift_orth

    # reset_fast clears accumulators/fast weights but keeps consolidated OWM state and projectors.
    cons_before = model.owm_out_cov_cons.clone()
    proj_before = model.owm_out_projector.clone()
    assert float(model.owm_out_cov_count.item()) > 0.0
    model.reset_fast()
    assert float(model.owm_out_cov_count.item()) == 0.0
    assert model.owm_out_cov_accum.count_nonzero() == 0
    assert torch.equal(model.owm_out_cov_cons, cons_before)
    assert torch.equal(model.owm_out_projector, proj_before)


def test_head_sgd_owm_matches_local_head_owm_including_bias():
    lr = 0.25
    common = dict(
        hidden_size=16, plastic_lr=lr, consolidation_rate=1.0,
        recurrent_plasticity=False, owm_gamma=50.0, seed=41,
    )
    local = build_model(ModelConfig(kind="plastic", **common))
    head = build_model(ModelConfig(kind="head_sgd", **common))
    assert isinstance(local, NeuroplasticNetwork) and isinstance(head, NeuroplasticNetwork)

    # Consolidate Task A identically on both models.
    x_a, _ = sample_batch(TaskSpec(rule="bit0", seed=41, task_cue=True), 32, "train")
    with torch.no_grad():
        _, st_l, _, _, _ = present(local, x_a)
        _, st_h, _, _, _ = present(head, x_a)
    local.observe_owm(st_l["h"])
    head.observe_owm(st_h["h"])
    local.consolidate()
    head.consolidate()
    assert torch.allclose(local.owm_out_projector, head.owm_out_projector, atol=1e-7)

    # Run 10 online steps on Task B; local readout+OWM must match head_sgd+OWM including bias.
    for idx in range(10):
        x_b, y_b = sample_batch(TaskSpec(rule="bit1", seed=1041, task_cue=True), 1, "support", idx)
        with torch.no_grad():
            _, _, prev_l, frame_l, _ = present(local, x_b)
        local.adapt(frame_l, y_b, prev_l)

        with torch.no_grad():
            _, st_h, _, _, _ = present(head, x_b)
        with torch.enable_grad():
            logits = F.linear(st_h["h"].detach(), head.readout.weight, head.readout.bias)
            loss = F.cross_entropy(logits, y_b)
            gw, gb = torch.autograd.grad(loss, (head.readout.weight, head.readout.bias))
        pw, pb = head.project_readout_update(gw, gb)
        with torch.no_grad():
            head.readout.weight.sub_(lr * pw)
            head.readout.bias.sub_(lr * pb)
        head.observe_owm(st_h["h"])

    assert torch.allclose(local.readout.weight + local.readout_fast + local.readout_consolidated,
                          head.readout.weight, atol=2e-6)
    assert torch.allclose(local.readout.bias + local.bias_fast + local.bias_consolidated,
                          head.readout.bias, atol=2e-6)


def test_preflight_spectrum_selectivity_and_oracle():
    # Rank-4 covariance in R^16 -> participation_ratio == 4, effective_rank == 4, k95 == 4.
    cov = torch.diag(torch.tensor([1.0, 1.0, 1.0, 1.0] + [0.0] * 12))
    sp = spectrum_diagnostics(cov)
    assert sp["dim"] == 16
    assert abs(sp["participation_ratio"] - 4.0) < 1e-6
    assert abs(sp["effective_rank"] - 4.0) < 1e-6
    assert sp["k95"] == 4 and sp["free_dims_95"] == 12

    # Subspace selectivity: Task A lives in coords 0:4, Task B in coords 4:8.
    torch.manual_seed(7)
    fa = torch.zeros(64, 16)
    fa[:, :4] = torch.randn(64, 4)
    fb = torch.zeros(64, 16)
    fb[:, 4:8] = torch.randn(64, 4)
    sel = subspace_selectivity(cov, fa, fb, gammas=(10.0, 100.0))
    assert sel["100.0"]["raw_rho_a"] < sel["10.0"]["raw_rho_a"]
    assert sel["100.0"]["raw_rho_b"] > 0.99
    assert sel["100.0"]["raw_selectivity"] > 1000.0
    assert sel["100.0"]["var_selectivity"] > 1000.0

    # Linear oracle: 100% on separable data, near chance on random labels.
    x_tr = torch.randn(256, 8)
    x_va = torch.randn(128, 8)
    y_sep_tr = (x_tr[:, 0] > 0).long()
    y_sep_va = (x_va[:, 0] > 0).long()
    sep = fit_linear_oracle(x_tr, y_sep_tr, x_va, y_sep_va)
    assert sep["val_accuracy"] > 0.95

    y_rnd_tr = torch.randint(0, 2, (256,))
    y_rnd_va = torch.randint(0, 2, (128,))
    rnd = fit_linear_oracle(x_tr, y_rnd_tr, x_va, y_rnd_va)
    assert 0.35 <= rnd["val_accuracy"] <= 0.65


def test_config_validation_and_present_sequence():
    # Protocol 3 accepts temporal rules, error_3factor, and owm_gamma > 0.
    cfg = ExperimentConfig(
        protocol_version=3, rule="match_01", target_rule="match_23",
        support_examples=256, recurrent_rule="error_3factor",
        recurrent_lr=0.1, owm_gamma=50.0,
    ).validate()
    assert cfg.protocol_version == 3

    # Protocol 2 rejects Phase 2 features and mixed static/temporal families.
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=2, owm_gamma=10.0).validate()
    with pytest.raises(ValueError):
        ExperimentConfig(protocol_version=3, rule="bit0", target_rule="match_23").validate()

    # tensors() and present() handle 3D temporal sequences cleanly.
    spec = TaskSpec(rule="match_01", delay=1, seed=3, task_cue=True)
    x, y = tensors(spec, 8, "train", 0, "cpu")
    assert x.shape == (8, 3, 12) and y.shape == (8,)
    model = build_model(ModelConfig(hidden_size=16, seed=3))
    logits, state, pre_state, last_frame, trace = present(model, x, delay=1)
    assert logits.shape == (8, 2)
    assert len(trace) == 3
    assert torch.equal(last_frame, x[:, -1])
    assert state["h"].shape == (8, 16) and pre_state["h"].shape == (8, 16)


def test_input_plasticity_and_3layer_owm_consolidation_and_reset():
    cfg = ModelConfig(
        hidden_size=16, plastic_lr=0.2, recurrent_rule="error_3factor",
        recurrent_lr=0.5, input_plasticity=True, input_lr=0.5,
        consolidation_rate=1.0, owm_gamma=200.0, seed=19,
    )
    model = build_model(cfg)
    assert isinstance(model, NeuroplasticNetwork)
    seq_a, _ = temporal_match_batch(TaskSpec(rule="match_01", seed=19, task_cue=True), 32, "train")
    with torch.no_grad():
        _, st_a, pre_a, _, _ = present(model, seq_a)
    model.observe_owm(h_out=st_a["h"], h_pre=pre_a["h"], x_in=seq_a)
    model.consolidate()
    assert model.owm_in_projector.shape == (13, 13)
    assert model.owm_out_projector.shape == (17, 17)
    assert model.owm_rec_projector.shape == (16, 16)

    seq_b, y_b = temporal_match_batch(TaskSpec(rule="match_23", seed=1019, task_cue=True), 16, "support")
    with torch.no_grad():
        _, _, pre_b, frame_b, _ = present(model, seq_b)
    model.adapt(frame_b, y_b, pre_b)
    assert model.input_fast.norm() > 0
    assert model.recurrent_fast.norm() > 0
    assert model.readout_fast.norm() > 0

    before_logits, _, _, _, _ = present(model, seq_b)
    model.consolidate()
    model.reset_fast()
    after_logits, _, _, _, _ = present(model, seq_b)
    assert torch.allclose(before_logits, after_logits, atol=1e-6)
    assert model.input_fast.count_nonzero() == 0
    assert model.input_consolidated.norm() > 0
    assert float(model.owm_in_cov_count.item()) == 0.0


@pytest.mark.parametrize("variant", ["arnp_full_owm", "head_sgd_owm", "gru_replay"])
def test_v3_end_to_end_persistence_reload_and_resume(tmp_path, variant):
    import json
    from arnp.control import atomic_json
    from arnp.runner import load_model, run_experiment

    base = dict(
        protocol_version=3, hidden_size=16, rule="match_01", target_rule="match_23",
        train_steps=4, batch_size=8, support_examples=4, online_batch_size=4,
        query_examples=8, checkpoint_every=2, consolidation_rate=1.0,
        normalize_input_columns=True, device="cpu", seed=7,
    )
    if variant == "arnp_full_owm":
        cfg = ExperimentConfig(
            model="plastic", recurrent_rule="error_3factor",
            recurrent_plasticity=True, input_plasticity=True,
            plastic_lr=0.3, recurrent_lr=1.0, input_lr=0.5, owm_gamma=50.0, **base,
        )
    elif variant == "head_sgd_owm":
        cfg = ExperimentConfig(
            model="head_sgd", recurrent_plasticity=False, input_plasticity=False,
            plastic_lr=0.3, online_learning_rate=0.3, owm_gamma=50.0, **base,
        )
    else:
        cfg = ExperimentConfig(
            model="sgd", online_learning_rate=0.1, replay_buffer_size=16, **base,
        )

    ref_dir = tmp_path / f"{variant}_ref"
    summary = run_experiment(cfg, ref_dir)
    assert summary["reset_loss"] == 0.0
    assert summary["reload_loss"] == 0.0
    assert "cl_mean_accuracy" in summary
    if variant == "arnp_full_owm":
        assert "baseline_owm" in summary
        assert summary["recurrent_dale_interference_after_support"] is not None
        assert summary["consolidation_erase_branches"]["1.0"]["target"] == summary["after_support"]["target"]["accuracy"]
    if variant == "gru_replay":
        exps = (ref_dir / "experiences.csv").read_text(encoding="utf-8")
        assert "used_replay" in exps

    # Stop early and resume must match uninterrupted checkpoint bit-for-bit.
    res_dir = tmp_path / f"{variant}_res"
    atomic_json(res_dir / "command.json", {"action": "stop"})
    run_experiment(cfg, res_dir)
    assert json.loads((res_dir / "status.json").read_text(encoding="utf-8"))["status"] == "stopped"
    atomic_json(res_dir / "command.json", {"action": "run"})
    run_experiment(cfg, res_dir, resume=True)
    m_ref, _ = load_model(ref_dir / "checkpoint.pt")
    m_res, _ = load_model(res_dir / "checkpoint.pt")
    assert all(torch.equal(v, m_res.state_dict()[k]) for k, v in m_ref.state_dict().items())
