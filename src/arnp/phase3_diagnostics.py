"""Pre-flight diagnostics and hardware benchmarks for Phase 3 scaling (seed 909, val only).

Verifies:
1. Gate G0: mup width-invariance (spectral radius, single-step update norms with/without OWM,
   shared-hyperparameter pretrain convergence and OWM eigenvalue invariance across H=64..1024).
2. Battery 3.1 pre-flight (seq_xor8, K=8 sequential rules without replay) across H in {64, 256, 1024},
   explicitly auditing head_sgd_owm, arnp_rec_owm (2-layer OWM), arnp_full_owm (3-layer OWM),
   arnp_no_owm and gru_sgd, plus Dale-clamp interference scaling and subspace utilization.
3. Battery 3.2 pre-flight (delayed temporal difficulty with distractors) comparing 3rd-order
   dparity (delay=2) and 2nd-order dmatch (delay=3) across H in {64, 256, 1024}, including the
   offline linear oracle ceiling at every width.
4. Real hardware benchmark (RAM, VRAM, Cholesky vs eigh time & accuracy, checkpoint sizes)
   up to H=2048 with explicit memory cleanup between widths.

Uses ONLY dev seed 909 and train/validation/support splits — never test split or final seeds.
"""
from __future__ import annotations

import copy
import gc
import io
import math
import os
import time
from typing import Any, Sequence

import psutil
import torch
from torch import Tensor
from torch.nn import functional as F

from .config import ExperimentConfig
from .models import (
    ConventionalRecurrentNetwork,
    ModelConfig,
    NeuroplasticNetwork,
    build_model,
    mup_adam_param_groups,
)
from .phase2_diagnostics import extract_features, fit_linear_oracle, spectrum_diagnostics
from .runner import evaluate, present, seed_everything, select_device, tensors
from .study_runner import (
    _dale_interference_ratio,
    initial_input_column_norm,
    normalize_input_columns_,
    online_update,
)
from .tasks import (
    DELAYED_INPUT_DIM,
    SEQ_XOR8_INPUT_DIM,
    SEQ_XOR8_RULES,
    TaskSpec,
    rule_input_dim,
)


def _cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 ** 2)


@torch.no_grad()
def spectral_radius(matrix: Tensor) -> float:
    """Exact spectral radius for H <= 256; deterministic block-subspace iteration for large H."""
    mat = matrix.detach().cpu().to(torch.float64)
    n = mat.shape[0]
    if n <= 256:
        return float(torch.linalg.eigvals(mat).abs().max().item())
    k = 10
    gen = torch.Generator().manual_seed(0)
    q = torch.randn((n, k), generator=gen, dtype=torch.float64)
    q[:, 0] = torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0)
    q[:, 1] = 1.0
    q, _ = torch.linalg.qr(q)
    for _ in range(50):
        q, _ = torch.linalg.qr(mat @ q)
    rayleigh = q.T @ (mat @ q)
    return float(torch.linalg.eigvals(rayleigh).abs().max().item())


def _build_mup_cfg(
    *,
    kind: str,
    rule: str,
    target_rule: str,
    hidden_size: int,
    seed: int,
    delay: int = 0,
    plastic_lr: float = 0.6,
    recurrent_lr: float = 2.5,
    input_lr: float = 0.5,
    online_lr: float = 0.05,
    owm_gamma: float = 0.0,
    recurrent_plasticity: bool = True,
    input_plasticity: bool = False,
    ei_balanced_timescales: bool = True,
) -> ExperimentConfig:
    return ExperimentConfig(
        protocol_version=4,
        model=kind,
        hidden_size=hidden_size,
        seed=seed,
        rule=rule,
        target_rule=target_rule,
        delay=delay,
        learning_rate=0.005,
        plastic_lr=plastic_lr,
        online_learning_rate=online_lr,
        consolidation_rate=1.0,
        recurrent_plasticity=recurrent_plasticity,
        recurrent_rule="error_3factor",
        recurrent_lr=recurrent_lr,
        input_plasticity=input_plasticity,
        input_lr=input_lr,
        owm_gamma=owm_gamma,
        online_batch_size=32,
        normalize_input_columns=True,
        width_scaling="mup",
        ei_balanced_timescales=ei_balanced_timescales,
    ).validate()


def _pretrain_mup(
    *,
    kind: str,
    rule: str,
    hidden_size: int,
    seed: int,
    device: str,
    train_steps: int,
    batch_size: int = 32,
    learning_rate: float = 0.005,
    delay: int = 0,
    normalize_cols: bool = True,
    ei_balanced_timescales: bool = True,
    owm_gamma: float = 0.0,
    allocate_owm: bool | None = None,
) -> tuple[torch.nn.Module, float]:
    seed_everything(seed)
    mcfg = ModelConfig(
        kind=kind,
        input_dim=rule_input_dim(rule),
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        consolidation_rate=1.0,
        seed=seed,
        recurrent_rule="error_3factor",
        owm_gamma=owm_gamma,
        width_scaling="mup",
        ei_balanced_timescales=ei_balanced_timescales,
        allocate_owm=allocate_owm,
    )
    model = build_model(mcfg, device)
    target_norm = initial_input_column_norm(model)
    if normalize_cols:
        normalize_input_columns_(model, target_norm)
    optimizer = torch.optim.Adam(mup_adam_param_groups(model, learning_rate))
    spec = TaskSpec(rule=rule, context="source", delay=delay, seed=seed, task_cue=True)
    model.train()
    for step in range(train_steps):
        x, y = tensors(spec, batch_size, "train", step * batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _, _, _, _ = present(model, x, delay)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if normalize_cols:
            normalize_input_columns_(model, target_norm)
    val = evaluate(model, spec, 256, device, delay=delay, split="validation")
    del optimizer
    return model, float(val["accuracy"])


@torch.no_grad()
def _consolidate_task_owm(
    model: NeuroplasticNetwork,
    spec: TaskSpec,
    *,
    device: str,
    delay: int = 0,
    count: int = 256,
    split: str = "train",
    include_input: bool = False,
) -> None:
    if not model.owm_allocated:
        return
    was_training = model.training
    model.eval()
    x, _ = tensors(spec, count, split, 0, device)
    _, st, pre, _, _ = present(model, x, delay)
    model.observe_owm(
        h_out=st["h"],
        h_pre=pre["h"],
        x_in=x if include_input else None,
    )
    saved_rate = model.config.consolidation_rate
    saved_cons = model.config.consolidation
    model.config.consolidation_rate = 1.0
    model.config.consolidation = True
    model.consolidate()
    model.config.consolidation_rate = saved_rate
    model.config.consolidation = saved_cons
    model.train(was_training)


def measure_mup_single_step_norms(
    hidden_size: int,
    *,
    input_dim: int = SEQ_XOR8_INPUT_DIM,
    seed: int = 909,
    owm_gamma: float = 0.0,
    device: str = "cpu",
) -> dict[str, float]:
    """Measure per-neuron RMS of Delta drive_rec, Delta drive_in and ||Delta logits_out||_2."""
    seed_everything(seed)
    cfg = ModelConfig(
        kind="plastic",
        input_dim=input_dim,
        hidden_size=hidden_size,
        plastic_lr=0.4,
        recurrent_rule="error_3factor",
        recurrent_lr=1.0,
        input_plasticity=True,
        input_lr=0.4,
        consolidation_rate=1.0,
        owm_gamma=owm_gamma,
        width_scaling="mup",
        ei_balanced_timescales=True,
        allocate_owm=(owm_gamma > 0),
        seed=seed,
    )
    model = build_model(cfg, device)
    assert isinstance(model, NeuroplasticNetwork)
    spec_a = TaskSpec(rule="xor8_01", context="source", seed=seed, task_cue=True)
    spec_b = TaskSpec(rule="xor8_23", context="source", seed=seed + 1000, task_cue=True)
    if owm_gamma > 0:
        _consolidate_task_owm(model, spec_a, device=device, count=128, split="train", include_input=True)

    x, y = tensors(spec_b, 32, "support", 0, device)
    with torch.no_grad():
        _, st_before, pre_state, frame, _ = present(model, x, delay=0)
        h_pre = pre_state["h"].clone()
        h_out = st_before["h"].clone()
        w_rec_before = model.effective_recurrent().clone()
        w_in_before = (model.input_projection.weight + model.input_fast + model.input_consolidated).clone()
        b_in_before = (model.input_projection.bias + model.input_bias_fast + model.input_bias_consolidated).clone()
        w_out_before = (model.readout.weight + model.readout_fast + model.readout_consolidated).clone()
        b_out_before = (model.readout.bias + model.bias_fast + model.bias_consolidated).clone()

    model.adapt(frame, y, pre_state)

    with torch.no_grad():
        dw_rec = model.effective_recurrent() - w_rec_before
        dw_in = (model.input_projection.weight + model.input_fast + model.input_consolidated) - w_in_before
        db_in = (model.input_projection.bias + model.input_bias_fast + model.input_bias_consolidated) - b_in_before
        dw_out = (model.readout.weight + model.readout_fast + model.readout_consolidated) - w_out_before
        db_out = (model.readout.bias + model.bias_fast + model.bias_consolidated) - b_out_before

        d_drive_rec = F.linear(h_pre, dw_rec)
        d_drive_in = F.linear(frame, dw_in, db_in)
        d_logits_out = F.linear(h_out, dw_out, db_out)
        # First-order logit contribution of rec and in updates through pre-update readout.
        _, _, drive_before = model._forward_with_drive(frame, pre_state)
        phi_p = (drive_before > 0).to(frame.dtype) * (1.0 - torch.tanh(drive_before).square())
        d_h_rec = model.activation_alpha * phi_p * d_drive_rec
        d_h_in = model.activation_alpha * phi_p * d_drive_in
        d_logits_rec = F.linear(d_h_rec, w_out_before)
        d_logits_in = F.linear(d_h_in, w_out_before)

        result = {
            "rms_delta_drive_rec": float(d_drive_rec.square().mean().sqrt().item()),
            "rms_delta_drive_in": float(d_drive_in.square().mean().sqrt().item()),
            "norm_delta_logits_out": float(d_logits_out.norm(dim=-1).mean().item()),
            "norm_delta_logits_rec": float(d_logits_rec.norm(dim=-1).mean().item()),
            "norm_delta_logits_in": float(d_logits_in.norm(dim=-1).mean().item()),
        }
    del model
    return result


def audit_gate_g0(
    *,
    widths: Sequence[int] = (64, 128, 256, 512, 1024),
    seed: int = 909,
    device: str = "cpu",
    train_steps: int = 150,
) -> dict[str, Any]:
    """Gate G0: spectral radius, mup step-norm invariance, shared-lr convergence & OWM spectrum."""
    rows: list[dict[str, Any]] = []
    for h in widths:
        seed_everything(seed)
        m_leg = build_model(ModelConfig(hidden_size=h, seed=seed, width_scaling="legacy"), "cpu")
        m_mup = build_model(
            ModelConfig(hidden_size=h, seed=seed, width_scaling="mup", ei_balanced_timescales=True),
            "cpu",
        )
        assert isinstance(m_leg, NeuroplasticNetwork) and isinstance(m_mup, NeuroplasticNetwork)
        rho_legacy = spectral_radius(m_leg.stable_recurrent())
        rho_mup = spectral_radius(m_mup.stable_recurrent())
        del m_leg, m_mup

        norms_no_owm = measure_mup_single_step_norms(h, seed=seed, owm_gamma=0.0, device=device)
        norms_owm = measure_mup_single_step_norms(h, seed=seed, owm_gamma=50.0, device=device)

        arnp, arnp_val = _pretrain_mup(
            kind="plastic", rule="xor8_01", hidden_size=h, seed=seed, device=device,
            train_steps=train_steps, owm_gamma=50.0, allocate_owm=True,
        )
        assert isinstance(arnp, NeuroplasticNetwork)
        spec_0 = TaskSpec(rule="xor8_01", context="source", seed=seed, task_cue=True)
        _consolidate_task_owm(arnp, spec_0, device=device, count=256, split="train", include_input=False)
        sp_out = spectrum_diagnostics(arnp.owm_out_cov_cons)
        sp_rec = spectrum_diagnostics(arnp.owm_rec_cov_cons)
        del arnp

        gru, gru_val = _pretrain_mup(
            kind="sgd", rule="xor8_01", hidden_size=h, seed=seed, device=device,
            train_steps=train_steps,
        )
        del gru
        _cleanup(device)

        rows.append({
            "hidden_size": h,
            "spectral_radius_legacy": rho_legacy,
            "spectral_radius_mup": rho_mup,
            "step_norms_no_owm": norms_no_owm,
            "step_norms_owm": norms_owm,
            "arnp_xor8_01_val_acc": arnp_val,
            "gru_xor8_01_val_acc": gru_val,
            "owm_out_max_eig": sp_out["max_eigenvalue"],
            "owm_out_trace": sp_out["trace"],
            "owm_out_eff_rank": sp_out["effective_rank"],
            "owm_rec_max_eig": sp_rec["max_eigenvalue"],
            "owm_rec_trace": sp_rec["trace"],
            "owm_rec_eff_rank": sp_rec["effective_rank"],
        })

    out_eigs = [r["owm_out_max_eig"] for r in rows]
    rec_eigs = [r["owm_rec_max_eig"] for r in rows]
    pass_spectral = all(r["spectral_radius_mup"] < 1.0 for r in rows)
    pass_conv = all(r["arnp_xor8_01_val_acc"] >= 0.95 and r["gru_xor8_01_val_acc"] >= 0.95 for r in rows)
    out_ratio = max(out_eigs) / max(min(out_eigs), 1e-12)
    rec_ratio = max(rec_eigs) / max(min(rec_eigs), 1e-12)
    pass_owm_inv = out_ratio <= 2.0 and rec_ratio <= 2.0
    return {
        "widths": list(widths),
        "rows": rows,
        "owm_out_max_eig_ratio": out_ratio,
        "owm_rec_max_eig_ratio": rec_ratio,
        "gate_g0_spectral_pass": pass_spectral,
        "gate_g0_convergence_pass": pass_conv,
        "gate_g0_owm_invariance_pass": pass_owm_inv,
        "gate_g0_pass": pass_spectral and pass_conv and pass_owm_inv,
    }


def _run_seq_xor8_chain(
    base_state: dict[str, Tensor],
    *,
    condition: str,
    hidden_size: int,
    seed: int,
    device: str,
    online_steps_per_task: int = 32,
    online_batch_size: int = 32,
    val_count: int = 256,
) -> dict[str, Any]:
    """Run K=8 sequential pairwise-XOR chain on validation split from shared pretrained weights."""
    specs = [
        TaskSpec(rule=rule, context="source", delay=0, seed=seed + 1000 * idx, task_cue=True)
        for idx, rule in enumerate(SEQ_XOR8_RULES)
    ]
    if condition == "head_sgd_owm":
        cfg = _build_mup_cfg(
            kind="head_sgd", rule=SEQ_XOR8_RULES[0], target_rule=SEQ_XOR8_RULES[1],
            hidden_size=hidden_size, seed=seed,
            plastic_lr=0.6, online_lr=0.6, owm_gamma=100.0,
            recurrent_plasticity=False, input_plasticity=False,
        )
    elif condition == "arnp_no_owm":
        cfg = _build_mup_cfg(
            kind="plastic", rule=SEQ_XOR8_RULES[0], target_rule=SEQ_XOR8_RULES[1],
            hidden_size=hidden_size, seed=seed,
            plastic_lr=0.4, recurrent_lr=2.5, owm_gamma=0.0,
            recurrent_plasticity=True, input_plasticity=False,
        )
    elif condition == "arnp_rec_owm":
        cfg = _build_mup_cfg(
            kind="plastic", rule=SEQ_XOR8_RULES[0], target_rule=SEQ_XOR8_RULES[1],
            hidden_size=hidden_size, seed=seed,
            plastic_lr=0.6, recurrent_lr=3.0, owm_gamma=100.0,
            recurrent_plasticity=True, input_plasticity=False,
        )
    elif condition == "arnp_full_owm":
        cfg = _build_mup_cfg(
            kind="plastic", rule=SEQ_XOR8_RULES[0], target_rule=SEQ_XOR8_RULES[1],
            hidden_size=hidden_size, seed=seed,
            plastic_lr=0.6, recurrent_lr=3.0, input_lr=0.4, owm_gamma=100.0,
            recurrent_plasticity=True, input_plasticity=True,
        )
    elif condition == "gru_sgd":
        cfg = _build_mup_cfg(
            kind="sgd", rule=SEQ_XOR8_RULES[0], target_rule=SEQ_XOR8_RULES[1],
            hidden_size=hidden_size, seed=seed, online_lr=0.1, owm_gamma=0.0,
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")

    mcfg = ModelConfig(
        kind=cfg.model,
        input_dim=SEQ_XOR8_INPUT_DIM,
        hidden_size=hidden_size,
        learning_rate=cfg.learning_rate,
        plastic_lr=cfg.plastic_lr,
        consolidation_rate=1.0,
        seed=seed,
        recurrent_plasticity=cfg.recurrent_plasticity,
        recurrent_rule="error_3factor",
        recurrent_lr=cfg.recurrent_lr,
        input_plasticity=cfg.input_plasticity,
        input_lr=cfg.input_lr,
        owm_gamma=cfg.owm_gamma,
        width_scaling="mup",
        ei_balanced_timescales=True,
        allocate_owm=(cfg.owm_gamma > 0),
    )
    model = build_model(mcfg, device)
    model.load_state_dict(base_state, strict=False)

    w_rec_base = (
        model.effective_recurrent().detach().cpu().clone()
        if isinstance(model, NeuroplasticNetwork)
        else None
    )
    if isinstance(model, NeuroplasticNetwork) and cfg.owm_gamma > 0:
        _consolidate_task_owm(
            model, specs[0], device=device, count=256, split="train",
            include_input=cfg.input_plasticity,
        )

    peak_after_task: list[float] = [
        float(evaluate(model, specs[0], val_count, device, delay=0, split="validation")["accuracy"])
    ]
    dale_history: list[float] = []

    for task_idx in range(1, len(specs)):
        spec = specs[task_idx]
        model.train()
        for step in range(online_steps_per_task):
            x, y = tensors(spec, online_batch_size, "support", step * online_batch_size, device)
            online_update(model, x, y, cfg)
        if isinstance(model, NeuroplasticNetwork):
            if cfg.owm_gamma > 0:
                model.consolidate()
            elif cfg.model == "plastic":
                model.consolidate()
            if w_rec_base is not None:
                dale_val = _dale_interference_ratio(model, w_rec_base, specs[0], device, delay=0)
                if dale_val is not None:
                    dale_history.append(dale_val)
        acc_now = float(evaluate(model, spec, val_count, device, delay=0, split="validation")["accuracy"])
        peak_after_task.append(acc_now)

    final_accs = [
        float(evaluate(model, sp, val_count, device, delay=0, split="validation")["accuracy"])
        for sp in specs
    ]
    forgetting_per_task = [
        peak_after_task[i] - final_accs[i] for i in range(len(specs) - 1)
    ]
    out_eff_rank = None
    rec_eff_rank = None
    in_eff_rank = None
    if isinstance(model, NeuroplasticNetwork) and model.owm_allocated:
        out_eff_rank = spectrum_diagnostics(model.owm_out_cov_cons)["effective_rank"]
        rec_eff_rank = spectrum_diagnostics(model.owm_rec_cov_cons)["effective_rank"]
        if cfg.input_plasticity:
            in_eff_rank = spectrum_diagnostics(model.owm_in_cov_cons)["effective_rank"]

    res = {
        "condition": condition,
        "hidden_size": hidden_size,
        "peak_after_task": peak_after_task,
        "final_task_accuracies": final_accs,
        "final_mean_accuracy": float(sum(final_accs) / len(final_accs)),
        "mean_acquisition_accuracy": float(sum(peak_after_task[1:]) / (len(peak_after_task) - 1)),
        "k85_retained": int(sum(a >= 0.85 for a in final_accs)),
        "mean_forgetting": float(sum(forgetting_per_task) / len(forgetting_per_task)),
        "out_eff_rank": out_eff_rank,
        "out_rank_fraction": (out_eff_rank / (hidden_size + 1)) if out_eff_rank is not None else None,
        "rec_eff_rank": rec_eff_rank,
        "rec_rank_fraction": (rec_eff_rank / hidden_size) if rec_eff_rank is not None else None,
        "in_eff_rank": in_eff_rank,
        "dale_interference_final": dale_history[-1] if dale_history else None,
        "dale_interference_mean": (sum(dale_history) / len(dale_history)) if dale_history else None,
    }
    del model
    _cleanup(device)
    return res


def audit_battery_3_1(
    *,
    widths: Sequence[int] = (64, 256, 1024),
    seed: int = 909,
    device: str = "cpu",
    pretrain_steps: int = 150,
    online_steps_per_task: int = 32,
) -> dict[str, Any]:
    """Battery 3.1 pre-flight on seq_xor8 (K=8 tasks) including head_sgd_owm audit."""
    results_by_width: dict[str, Any] = {}
    for h in widths:
        arnp_base, arnp_t1_acc = _pretrain_mup(
            kind="plastic", rule=SEQ_XOR8_RULES[0], hidden_size=h, seed=seed, device=device,
            train_steps=pretrain_steps, allocate_owm=False,
        )
        arnp_state = {k: v.detach().cpu().clone() for k, v in arnp_base.state_dict().items()}
        del arnp_base
        _cleanup(device)

        gru_base, gru_t1_acc = _pretrain_mup(
            kind="sgd", rule=SEQ_XOR8_RULES[0], hidden_size=h, seed=seed, device=device,
            train_steps=pretrain_steps,
        )
        gru_state = {k: v.detach().cpu().clone() for k, v in gru_base.state_dict().items()}
        del gru_base
        _cleanup(device)

        cond_results: dict[str, Any] = {}
        for cond in ("head_sgd_owm", "arnp_no_owm", "arnp_rec_owm", "arnp_full_owm"):
            cond_results[cond] = _run_seq_xor8_chain(
                arnp_state, condition=cond, hidden_size=h, seed=seed, device=device,
                online_steps_per_task=online_steps_per_task,
            )
        cond_results["gru_sgd"] = _run_seq_xor8_chain(
            gru_state, condition="gru_sgd", hidden_size=h, seed=seed, device=device,
            online_steps_per_task=online_steps_per_task,
        )
        del arnp_state, gru_state
        _cleanup(device)
        results_by_width[str(h)] = {
            "arnp_task1_val_acc": arnp_t1_acc,
            "gru_task1_val_acc": gru_t1_acc,
            "conditions": cond_results,
        }
    return {
        "rules": list(SEQ_XOR8_RULES),
        "num_tasks": len(SEQ_XOR8_RULES),
        "input_dim": SEQ_XOR8_INPUT_DIM,
        "pretrain_steps": pretrain_steps,
        "online_steps_per_task": online_steps_per_task,
        "online_batch_size": 32,
        "widths": list(widths),
        "by_width": results_by_width,
    }


def _audit_delayed_candidate(
    *,
    name: str,
    rule_a: str,
    rule_b: str,
    delay: int,
    widths: Sequence[int],
    seed: int,
    device: str,
    pretrain_steps: int = 250,
    online_steps: int = 128,
    online_batch_size: int = 32,
    oracle_train: int = 2048,
    val_count: int = 512,
) -> dict[str, Any]:
    spec_a = TaskSpec(rule=rule_a, context="source", delay=delay, seed=seed, task_cue=True)
    spec_b = TaskSpec(rule=rule_b, context="source", delay=delay, seed=seed + 1000, task_cue=True)
    by_width: dict[str, Any] = {}

    for h in widths:
        arnp_base, arnp_a_acc = _pretrain_mup(
            kind="plastic", rule=rule_a, hidden_size=h, seed=seed, device=device,
            train_steps=pretrain_steps, delay=delay, allocate_owm=False,
        )
        assert isinstance(arnp_base, NeuroplasticNetwork)
        h_tr, _, y_tr, _ = extract_features(arnp_base, spec_b, oracle_train, "train", device, delay=delay)
        h_va, _, y_va, _ = extract_features(arnp_base, spec_b, val_count, "validation", device, delay=delay)
        oracle = fit_linear_oracle(h_tr, y_tr, h_va, y_va)
        del h_tr, y_tr, h_va, y_va
        arnp_state = {k: v.detach().cpu().clone() for k, v in arnp_base.state_dict().items()}
        del arnp_base
        _cleanup(device)

        gru_base, gru_a_acc = _pretrain_mup(
            kind="sgd", rule=rule_a, hidden_size=h, seed=seed, device=device,
            train_steps=pretrain_steps, delay=delay,
        )
        gru_state = {k: v.detach().cpu().clone() for k, v in gru_base.state_dict().items()}
        del gru_base
        _cleanup(device)

        conds: dict[str, Any] = {}
        for cond, cfg_kwargs, state_dict in [
            ("head_sgd_owm", dict(kind="head_sgd", plastic_lr=0.5, online_lr=0.5, owm_gamma=100.0,
                                  recurrent_plasticity=False, input_plasticity=False), arnp_state),
            ("arnp_full_no_owm", dict(kind="plastic", plastic_lr=0.2, recurrent_lr=1.5, input_lr=0.4,
                                      owm_gamma=0.0, recurrent_plasticity=True, input_plasticity=True), arnp_state),
            ("arnp_full_owm", dict(kind="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5,
                                   owm_gamma=50.0, recurrent_plasticity=True, input_plasticity=True), arnp_state),
            ("gru_sgd", dict(kind="sgd", online_lr=0.05, owm_gamma=0.0), gru_state),
        ]:
            cfg = _build_mup_cfg(
                rule=rule_a, target_rule=rule_b, hidden_size=h, seed=seed, delay=delay, **cfg_kwargs
            )
            mcfg = ModelConfig(
                kind=cfg.model, input_dim=DELAYED_INPUT_DIM, hidden_size=h,
                learning_rate=cfg.learning_rate, plastic_lr=cfg.plastic_lr,
                consolidation_rate=1.0, seed=seed,
                recurrent_plasticity=cfg.recurrent_plasticity,
                recurrent_rule="error_3factor",
                recurrent_lr=cfg.recurrent_lr,
                input_plasticity=cfg.input_plasticity,
                input_lr=cfg.input_lr,
                owm_gamma=cfg.owm_gamma,
                width_scaling="mup",
                ei_balanced_timescales=True,
                allocate_owm=(cfg.owm_gamma > 0),
            )
            model = build_model(mcfg, device)
            model.load_state_dict(state_dict, strict=False)
            if isinstance(model, NeuroplasticNetwork) and cfg.owm_gamma > 0:
                _consolidate_task_owm(
                    model, spec_a, device=device, delay=delay, count=256,
                    split="train", include_input=cfg.input_plasticity,
                )
            model.train()
            for step in range(online_steps):
                x, y = tensors(spec_b, online_batch_size, "support", step * online_batch_size, device)
                online_update(model, x, y, cfg)
            b_acc = float(evaluate(model, spec_b, val_count, device, delay=delay, split="validation")["accuracy"])
            a_after_b = float(evaluate(model, spec_a, val_count, device, delay=delay, split="validation")["accuracy"])
            conds[cond] = {
                "task_b_val_acc": b_acc,
                "task_a_after_b_val_acc": a_after_b,
            }
            del model
            _cleanup(device)

        del arnp_state, gru_state
        _cleanup(device)
        by_width[str(h)] = {
            "arnp_task_a_val_acc": arnp_a_acc,
            "gru_task_a_val_acc": gru_a_acc,
            "linear_oracle_task_b_val_acc": oracle["val_accuracy"],
            "linear_oracle_best_l2": oracle["best_l2"],
            "gate_oracle_le_65pct": bool(oracle["val_accuracy"] <= 0.65),
            "conditions": conds,
        }

    return {
        "name": name,
        "rule_a": rule_a,
        "rule_b": rule_b,
        "delay": delay,
        "input_dim": DELAYED_INPUT_DIM,
        "pretrain_steps": pretrain_steps,
        "online_steps": online_steps,
        "online_batch_size": online_batch_size,
        "widths": list(widths),
        "by_width": by_width,
    }


def audit_battery_3_2(
    *,
    widths: Sequence[int] = (64, 256, 1024),
    seed: int = 909,
    device: str = "cpu",
    pretrain_steps: int = 250,
    online_steps: int = 128,
) -> dict[str, Any]:
    """Battery 3.2 pre-flight: compare 3rd-order dparity (L=2) and 2nd-order dmatch (L=3)."""
    cand_parity = _audit_delayed_candidate(
        name="dparity_delay2", rule_a="dparity_012", rule_b="dparity_345",
        delay=2, widths=widths, seed=seed, device=device,
        pretrain_steps=pretrain_steps, online_steps=online_steps,
    )
    cand_match = _audit_delayed_candidate(
        name="dmatch_delay3", rule_a="dmatch_01", rule_b="dmatch_23",
        delay=3, widths=widths, seed=seed, device=device,
        pretrain_steps=pretrain_steps, online_steps=online_steps,
    )
    return {
        "candidates": {
            "dparity_delay2": cand_parity,
            "dmatch_delay3": cand_match,
        }
    }


def benchmark_hardware_scaling(
    *,
    widths: Sequence[int] = (64, 128, 256, 512, 1024, 2048),
    seed: int = 909,
    device: str = "cpu",
    gamma: float = 50.0,
) -> list[dict[str, Any]]:
    """Measure real RAM, VRAM, Cholesky vs eigh time & diff, step time and checkpoint sizes."""
    rows: list[dict[str, Any]] = []
    spec = TaskSpec(rule="dparity_012", context="source", delay=2, seed=seed, task_cue=True)

    for h in widths:
        _cleanup(device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rss_before = _rss_mb()

        # 1. Measure non-OWM (allocate_owm=False) vs OWM (allocate_owm=True) state_dict sizes.
        m_no_owm = build_model(
            ModelConfig(
                kind="plastic", input_dim=DELAYED_INPUT_DIM, hidden_size=h,
                owm_gamma=0.0, width_scaling="mup", ei_balanced_timescales=True, seed=seed,
            ),
            "cpu",
        )
        buf_no_owm = io.BytesIO()
        torch.save(m_no_owm.state_dict(), buf_no_owm)
        ckpt_no_owm_mb = len(buf_no_owm.getvalue()) / (1024.0 ** 2)
        del buf_no_owm, m_no_owm
        _cleanup(device)

        model = build_model(
            ModelConfig(
                kind="plastic", input_dim=DELAYED_INPUT_DIM, hidden_size=h,
                plastic_lr=0.4, recurrent_rule="error_3factor", recurrent_lr=1.5,
                input_plasticity=True, input_lr=0.4, consolidation_rate=1.0,
                owm_gamma=gamma, width_scaling="mup", ei_balanced_timescales=True, seed=seed,
            ),
            device,
        )
        assert isinstance(model, NeuroplasticNetwork)
        x, y = tensors(spec, 32, "support", 0, device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            with torch.no_grad():
                _, _, pre_state, frame, _ = present(model, x, delay=2)
            model.adapt(frame, y, pre_state)
        if device == "cuda":
            torch.cuda.synchronize()
        online_step_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        # Populate normalized covariance on 256 samples for realistic SPD spectrum.
        x_cov, _ = tensors(spec, 256, "train", 0, device)
        with torch.no_grad():
            _, st_cov, pre_cov, _, _ = present(model, x_cov, delay=2)
        model.observe_owm(h_out=st_cov["h"], h_pre=pre_cov["h"], x_in=x_cov)
        mean_out = (model.owm_out_cov_accum / model.owm_out_cov_count).detach()

        # Time exact CPU float64 Cholesky projector.
        t_chol0 = time.perf_counter()
        proj_chol = NeuroplasticNetwork._psd_projector(mean_out, gamma)
        chol_ms = (time.perf_counter() - t_chol0) * 1000.0
        rss_after_chol = _rss_mb()

        # Time reference CPU float64 eigh projector and check exact numerical agreement.
        t_eigh0 = time.perf_counter()
        sym = 0.5 * (mean_out + mean_out.T).detach().cpu().to(torch.float64)
        eigvals, eigvecs = torch.linalg.eigh(sym)
        inv_diag = 1.0 / (1.0 + float(gamma) * eigvals.clamp(min=0.0))
        proj_eigh = (eigvecs * inv_diag.unsqueeze(0)) @ eigvecs.T
        proj_eigh = (0.5 * (proj_eigh + proj_eigh.T)).to(dtype=mean_out.dtype, device=mean_out.device)
        eigh_ms = (time.perf_counter() - t_eigh0) * 1000.0
        rss_after_eigh = _rss_mb()
        max_abs_diff = float((proj_chol - proj_eigh).abs().max().item())
        del sym, eigvals, eigvecs, inv_diag, proj_chol, proj_eigh, mean_out, x, y, x_cov, st_cov, pre_cov

        # Measure compact state_dict checkpoint size.
        buf_owm = io.BytesIO()
        torch.save(model.state_dict(), buf_owm)
        ckpt_owm_mb = len(buf_owm.getvalue()) / (1024.0 ** 2)
        del buf_owm

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            if device == "cuda"
            else 0.0
        )
        param_count = sum(p.numel() for p in model.parameters())
        buffer_count = sum(b.numel() for b in model.buffers())
        del model
        _cleanup(device)
        rss_after_cleanup = _rss_mb()

        rows.append({
            "hidden_size": h,
            "parameters": param_count,
            "owm_model_buffer_values": buffer_count,
            "ckpt_no_owm_mb": round(ckpt_no_owm_mb, 3),
            "ckpt_owm_compact_mb": round(ckpt_owm_mb, 3),
            "online_step_ms_b32_t4": round(online_step_ms, 3),
            "cholesky_ms": round(chol_ms, 3),
            "eigh_ms": round(eigh_ms, 3),
            "cholesky_speedup": round(eigh_ms / max(chol_ms, 1e-6), 2),
            "cholesky_vs_eigh_max_abs_diff": max_abs_diff,
            "peak_vram_mb": round(peak_vram_mb, 2),
            "rss_before_mb": round(rss_before, 1),
            "rss_after_chol_mb": round(rss_after_chol, 1),
            "rss_after_eigh_mb": round(rss_after_eigh, 1),
            "rss_after_cleanup_mb": round(rss_after_cleanup, 1),
        })
    return rows


def run_phase3_preflight(
    *,
    device: str = "auto",
    seed: int = 909,
    g0_widths: Sequence[int] = (64, 128, 256, 512, 1024),
    battery_widths: Sequence[int] = (64, 256, 1024),
    benchmark_widths: Sequence[int] = (64, 128, 256, 512, 1024, 2048),
) -> dict[str, Any]:
    """Run all Phase 3 pre-flight checks on dev seed 909 (validation split only)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    resolved_device = select_device(device)
    started = time.perf_counter()

    print(f"[phase3 preflight] device={resolved_device}, seed={seed}: running Gate G0...", flush=True)
    g0 = audit_gate_g0(widths=g0_widths, seed=seed, device=resolved_device)
    print(f"[phase3 preflight] Gate G0 done ({time.perf_counter() - started:.1f}s), running Battery 3.1...", flush=True)
    b31 = audit_battery_3_1(widths=battery_widths, seed=seed, device=resolved_device)
    print(f"[phase3 preflight] Battery 3.1 done ({time.perf_counter() - started:.1f}s), running Battery 3.2...", flush=True)
    b32 = audit_battery_3_2(widths=battery_widths, seed=seed, device=resolved_device)
    print(f"[phase3 preflight] Battery 3.2 done ({time.perf_counter() - started:.1f}s), running Hardware Benchmark...", flush=True)
    hw = benchmark_hardware_scaling(widths=benchmark_widths, seed=seed, device=resolved_device)
    print(f"[phase3 preflight] Hardware Benchmark done ({time.perf_counter() - started:.1f}s).", flush=True)

    return {
        "source": "real_synthetic",
        "protocol": "arnp-phase3-preflight-v1",
        "seed": seed,
        "device": resolved_device,
        "validation_only_no_test_split": True,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "gate_g0_mup_stability": g0,
        "battery_3_1_seq_xor8": b31,
        "battery_3_2_delayed_temporal": b32,
        "hardware_benchmark": hw,
    }
