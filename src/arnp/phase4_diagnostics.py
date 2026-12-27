"""Pre-flight diagnostics for Phase 4 (dendritic gating + forward e-prop, seed 909, val only).

Audits:
1. Gate G0: mup width-invariance with dendritic gating (R=16) across H in {64, 256, 1024}:
   exact parameter counts vs GRU, initial spectral radius & E/I gate balance, single-step
   update norms (including Delta u_gate) with/without OWM, pretraining convergence on
   dmatch_01 (L=1, 2, 3) vs ungated ARNP and GRU, and H0 linear oracle ceiling on dmatch_23.
2. Fine check 1 (OWM P_in & P_rec selectivity under distractors): eigenvalues, effective
   rank, and directional pass-through of P_in across all episode frames {x_0..x_T} for
   Task A vs Task B, cue-flip direction, bits 0:8, and role coordinate, plus joint W_in/W_gate
   column norm distribution after pretraining.
3. Fine check 2 (Credit assignment & Dale ablation on L=1, 2 at H=256): compares
   arnp_ungated_owm, head_sgd_owm_dg, arnp_dg_no_owm, arnp_dg_1step_owm,
   arnp_dg_eprop_in_owm (gate frozen), arnp_dg_eprop_in_gate_owm (gate plastic),
   arnp_dg_eprop_in_owm_dale (dale_clamp=True) and gru_sgd — reporting Task A base,
   Task B acquisition, Task A retention, OOD transfer B, Task B final, forgetting and CL mean.
4. Battery 4.2B preview (H in {64, 256, 1024} x L in {1, 2, 3}) with one shared mup
   hyperparameter set.

Uses ONLY dev seed 909 and train/validation/support splits — never test split or final seeds.
"""
from __future__ import annotations

import gc
import math
import time
from typing import Any, Sequence

import psutil
import torch
from torch import Tensor
from torch.nn import functional as F

from .config import ExperimentConfig
from .models import (
    ModelConfig,
    NeuroplasticNetwork,
    build_model,
    mup_adam_param_groups,
)
from .phase2_diagnostics import extract_features, fit_linear_oracle, spectrum_diagnostics
from .phase3_diagnostics import spectral_radius
from .runner import evaluate, present, seed_everything, select_device, tensors
from .study_runner import (
    _dale_interference_ratio,
    initial_input_column_norm,
    normalize_input_columns_,
    online_update,
)
from .tasks import DELAYED_INPUT_DIM, TaskSpec, rule_input_dim


def _cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 ** 2)


def _param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def observe_episode_owm(
    model: NeuroplasticNetwork,
    x_seq: Tensor,
    *,
    include_input: bool = False,
) -> None:
    """Run sequence [B, T, D] forward and accumulate multi-step OWM covariances."""
    if not model.owm_allocated:
        return
    was_training = model.training
    model.eval()
    state = model.initial_state(x_seq.shape[0])
    h_pre_steps: list[Tensor] = []
    pre_state = state
    for tick in range(x_seq.shape[1]):
        pre_state = state
        if tick > 0:
            h_pre_steps.append(pre_state["h"].detach())
        _, state = model(x_seq[:, tick], pre_state)
    owm_h_pre = torch.stack(h_pre_steps, dim=1) if h_pre_steps else pre_state["h"].detach()
    model.observe_owm(
        h_out=state["h"].detach(),
        h_pre=owm_h_pre,
        x_in=x_seq if include_input else None,
    )
    model.train(was_training)


@torch.no_grad()
def consolidate_task_owm_multistep(
    model: NeuroplasticNetwork,
    spec: TaskSpec,
    *,
    device: str,
    count: int = 256,
    split: str = "train",
    include_input: bool = False,
) -> None:
    if not model.owm_allocated:
        return
    x, _ = tensors(spec, count, split, 0, device)
    observe_episode_owm(model, x, include_input=include_input)
    saved_rate = model.config.consolidation_rate
    saved_cons = model.config.consolidation
    model.config.consolidation_rate = 1.0
    model.config.consolidation = True
    model.consolidate()
    model.config.consolidation_rate = saved_rate
    model.config.consolidation = saved_cons


def measure_mup_gated_step_norms(
    hidden_size: int,
    *,
    delay: int = 1,
    seed: int = 909,
    owm_gamma: float = 0.0,
    gate_rank: int = 16,
    device: str = "cpu",
) -> dict[str, float]:
    """Measure per-neuron RMS of Delta drive_rec, Delta drive_in, Delta u_gate and ||Delta logits||."""
    seed_everything(seed)
    cfg = ModelConfig(
        kind="plastic",
        input_dim=DELAYED_INPUT_DIM,
        hidden_size=hidden_size,
        plastic_lr=0.4,
        recurrent_rule="error_3factor",
        recurrent_lr=1.5,
        input_plasticity=True,
        input_lr=0.4,
        consolidation_rate=1.0,
        owm_gamma=owm_gamma,
        width_scaling="mup",
        ei_balanced_timescales=True,
        allocate_owm=(owm_gamma > 0),
        dale_clamp=False,
        dendritic_gating=True,
        dendritic_gate_rank=gate_rank,
        online_credit="eprop",
        gate_plasticity=True,
        gate_lr=0.4,
        seed=seed,
    )
    model = build_model(cfg, device)
    assert isinstance(model, NeuroplasticNetwork)
    spec_a = TaskSpec(rule="dmatch_01", context="source", delay=delay, seed=seed, task_cue=True)
    spec_b = TaskSpec(rule="dmatch_23", context="source", delay=delay, seed=seed + 1000, task_cue=True)
    if owm_gamma > 0:
        consolidate_task_owm_multistep(model, spec_a, device=device, count=128, split="train", include_input=True)

    x, y = tensors(spec_b, 32, "support", 0, device)
    with torch.no_grad():
        _, st_before, pre_state, frame, _ = present(model, x, delay=delay)
        h_pre = pre_state["h"].clone()
        h_out = st_before["h"].clone()
        w_rec_before = model.effective_recurrent().clone()
        w_in_before = (model.input_projection.weight + model.input_fast + model.input_consolidated).clone()
        b_in_before = (model.input_projection.bias + model.input_bias_fast + model.input_bias_consolidated).clone()
        w_gate_before = (model.gate_in.weight + model.gate_in_fast + model.gate_in_consolidated).clone()
        b_gate_before = (model.gate_in.bias + model.gate_bias_fast + model.gate_bias_consolidated).clone()
        w_out_before = (model.readout.weight + model.readout_fast + model.readout_consolidated).clone()
        b_out_before = (model.readout.bias + model.bias_fast + model.bias_consolidated).clone()

    model.adapt_sequence(x, y)

    with torch.no_grad():
        dw_rec = model.effective_recurrent() - w_rec_before
        dw_in = (model.input_projection.weight + model.input_fast + model.input_consolidated) - w_in_before
        db_in = (model.input_projection.bias + model.input_bias_fast + model.input_bias_consolidated) - b_in_before
        dw_gate = (model.gate_in.weight + model.gate_in_fast + model.gate_in_consolidated) - w_gate_before
        db_gate = (model.gate_in.bias + model.gate_bias_fast + model.gate_bias_consolidated) - b_gate_before
        dw_out = (model.readout.weight + model.readout_fast + model.readout_consolidated) - w_out_before
        db_out = (model.readout.bias + model.bias_fast + model.bias_consolidated) - b_out_before

        d_drive_rec = F.linear(h_pre, dw_rec)
        d_drive_in = F.linear(frame, dw_in, db_in)
        d_u_gate = F.linear(frame, dw_gate, db_gate)
        d_logits_out = F.linear(h_out, dw_out, db_out)

        result = {
            "rms_delta_drive_rec": float(d_drive_rec.square().mean().sqrt().item()),
            "rms_delta_drive_in": float(d_drive_in.square().mean().sqrt().item()),
            "rms_delta_u_gate": float(d_u_gate.square().mean().sqrt().item()),
            "norm_delta_logits_out": float(d_logits_out.norm(dim=-1).mean().item()),
        }
    del model
    return result


def pretrain_phase4_model(
    *,
    kind: str,
    rule: str,
    hidden_size: int,
    delay: int,
    seed: int,
    device: str,
    train_steps: int = 400,
    batch_size: int = 32,
    learning_rate: float = 0.005,
    dendritic_gating: bool = True,
    dendritic_gate_rank: int = 16,
    normalize_cols: bool = True,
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
        ei_balanced_timescales=True,
        allocate_owm=allocate_owm,
        dale_clamp=True,
        dendritic_gating=(dendritic_gating if kind in {"plastic", "frozen", "head_sgd"} else False),
        dendritic_gate_rank=dendritic_gate_rank,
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
def audit_input_owm_selectivity(
    model: NeuroplasticNetwork,
    *,
    spec_a: TaskSpec,
    spec_b: TaskSpec,
    device: str,
    gamma: float = 50.0,
    count: int = 256,
) -> dict[str, Any]:
    """Audit P_in eigenvalues, effective rank, directional pass-through and W_in/W_gate norms."""
    assert model.owm_allocated
    saved_gamma = model.config.owm_gamma
    model.config.owm_gamma = gamma
    consolidate_task_owm_multistep(model, spec_a, device=device, count=count, split="train", include_input=True)

    sp_in = spectrum_diagnostics(model.owm_in_cov_cons)
    sp_rec = spectrum_diagnostics(model.owm_rec_cov_cons)
    sp_out = spectrum_diagnostics(model.owm_out_cov_cons)

    p_in = model.owm_in_projector.detach().cpu().to(torch.float64)
    p_rec = model.owm_rec_projector.detach().cpu().to(torch.float64)
    inv_sqrt_sd = 1.0 / math.sqrt(model._input_scale)
    inv_sqrt_sh = 1.0 / math.sqrt(model._hidden_scale)

    def _aug_x(spec: TaskSpec) -> Tensor:
        x, _ = tensors(spec, count, "validation", 0, device)
        x_flat = x.reshape(-1, model.config.input_dim) * inv_sqrt_sd
        return model._augment_bias(x_flat).detach().cpu().to(torch.float64)

    def _pass_ratio(mat_x: Tensor, proj: Tensor) -> float:
        proj_x = mat_x @ proj
        return float((proj_x.square().sum() / mat_x.square().sum().clamp(min=1e-12)).item())

    xa = _aug_x(spec_a)
    xb = _aug_x(spec_b)
    pass_a = _pass_ratio(xa, p_in)
    pass_b = _pass_ratio(xb, p_in)

    # Probe exact coordinate subspaces in normalized [x/sqrt(s_D), 1] basis.
    dim = model.config.input_dim + 1
    e_bits = torch.eye(dim, dtype=torch.float64)[:8]
    bits_pass = float(((e_bits @ p_in).square().sum() / 8.0).item())
    e_role = torch.zeros(1, dim, dtype=torch.float64)
    e_role[0, 14] = 1.0
    role_pass = float((e_role @ p_in).square().sum().item())
    # Task B cue flip relative to Task A: [coords 11:14 = +1/sqrt(s_D), bias=1] vs Task A [-1/sqrt(s_D), bias=1].
    v_flip = torch.zeros(1, dim, dtype=torch.float64)
    v_flip[0, 11:14] = 1.0 * inv_sqrt_sd
    v_flip[0, -1] = 1.0
    v_flip = v_flip / v_flip.norm()
    cue_flip_pass = float((v_flip @ p_in).square().sum().item())
    v_a_cue = torch.zeros(1, dim, dtype=torch.float64)
    v_a_cue[0, 11:14] = -1.0 * inv_sqrt_sd
    v_a_cue[0, -1] = 1.0
    v_a_cue = v_a_cue / v_a_cue.norm()
    cue_a_pass = float((v_a_cue @ p_in).square().sum().item())

    # Recurrent P_rec selectivity on final presynaptic state h_{T-1}.
    def _h_pre(spec: TaskSpec) -> Tensor:
        x, _ = tensors(spec, count, "validation", 0, device)
        _, _, pre, _, _ = present(model, x, delay=spec.delay)
        return (pre["h"] * inv_sqrt_sh).detach().cpu().to(torch.float64)

    ha = _h_pre(spec_a)
    hb = _h_pre(spec_b)
    rec_pass_a = _pass_ratio(ha, p_rec)
    rec_pass_b = _pass_ratio(hb, p_rec)

    # Column norms of W_in and W_gate_in after joint column-normalized pretraining.
    w_in_norms = model.input_projection.weight.detach().norm(dim=0).cpu()
    col_stats: dict[str, Any] = {
        "w_in_bits01_norm": float(w_in_norms[0:2].mean().item()),
        "w_in_bits23_norm": float(w_in_norms[2:4].mean().item()),
        "w_in_bits47_norm": float(w_in_norms[4:8].mean().item()),
        "w_in_cue_norm": float(w_in_norms[11:14].mean().item()),
        "w_in_role_norm": float(w_in_norms[14].item()),
    }
    if model.config.dendritic_gating:
        w_g_norms = model.gate_in.weight.detach().norm(dim=0).cpu()
        col_stats.update({
            "w_gate_bits01_norm": float(w_g_norms[0:2].mean().item()),
            "w_gate_bits23_norm": float(w_g_norms[2:4].mean().item()),
            "w_gate_bits47_norm": float(w_g_norms[4:8].mean().item()),
            "w_gate_nuis_norm": float(w_g_norms[8:11].mean().item()),
            "w_gate_cue_norm": float(w_g_norms[11:14].mean().item()),
            "w_gate_role_norm": float(w_g_norms[14].item()),
        })

    model.config.owm_gamma = saved_gamma
    return {
        "gamma": gamma,
        "delay": spec_a.delay,
        "in_max_eig": sp_in["max_eigenvalue"],
        "in_min_eig": sp_in["min_eigenvalue"],
        "in_eff_rank": sp_in["effective_rank"],
        "in_rank_fraction": sp_in["effective_rank"] / dim,
        "in_pass_task_a": pass_a,
        "in_pass_task_b": pass_b,
        "in_pass_bits_0_7": bits_pass,
        "in_pass_role": role_pass,
        "in_pass_task_a_cue_vec": cue_a_pass,
        "in_pass_task_b_cue_flip_vec": cue_flip_pass,
        "rec_max_eig": sp_rec["max_eigenvalue"],
        "rec_eff_rank": sp_rec["effective_rank"],
        "rec_rank_fraction": sp_rec["effective_rank"] / model.config.hidden_size,
        "rec_pass_task_a": rec_pass_a,
        "rec_pass_task_b": rec_pass_b,
        "out_max_eig": sp_out["max_eigenvalue"],
        "out_eff_rank": sp_out["effective_rank"],
        "column_norms": col_stats,
    }


def audit_gate_g0_phase4(
    *,
    widths: Sequence[int] = (64, 256, 1024),
    seed: int = 909,
    device: str = "cpu",
    train_steps: int = 400,
    gate_rank: int = 16,
) -> dict[str, Any]:
    """Gate G0: mup stability, param efficiency, pretrain convergence on L=1,2,3 and H0 oracle."""
    rows: list[dict[str, Any]] = []
    for h in widths:
        seed_everything(seed)
        m_ung = build_model(
            ModelConfig(input_dim=DELAYED_INPUT_DIM, hidden_size=h, seed=seed,
                        width_scaling="mup", ei_balanced_timescales=True, dendritic_gating=False),
            "cpu",
        )
        m_dg = build_model(
            ModelConfig(input_dim=DELAYED_INPUT_DIM, hidden_size=h, seed=seed,
                        width_scaling="mup", ei_balanced_timescales=True,
                        dendritic_gating=True, dendritic_gate_rank=gate_rank),
            "cpu",
        )
        m_gru = build_model(
            ModelConfig(kind="sgd", input_dim=DELAYED_INPUT_DIM, hidden_size=h, seed=seed,
                        width_scaling="mup"),
            "cpu",
        )
        assert isinstance(m_dg, NeuroplasticNetwork)
        rho_mup_dg = spectral_radius(m_dg.stable_recurrent())
        with torch.no_grad():
            g0 = torch.sigmoid(m_dg.gate_in.bias)
            n_inh = max(1, round(h * 0.2))
            g0_exc = float(g0[:-n_inh].mean().item())
            g0_inh = float(g0[-n_inh:].mean().item())
        p_ung, p_dg, p_gru = _param_count(m_ung), _param_count(m_dg), _param_count(m_gru)
        del m_ung, m_dg, m_gru

        norms_no_owm = measure_mup_gated_step_norms(h, delay=1, seed=seed, owm_gamma=0.0, gate_rank=gate_rank, device=device)
        norms_owm = measure_mup_gated_step_norms(h, delay=1, seed=seed, owm_gamma=50.0, gate_rank=gate_rank, device=device)

        # Pretraining convergence check on dmatch_01 (L=1, L=2) + H0 linear oracle on dmatch_23.
        pretrain_by_delay: dict[str, Any] = {}
        for delay in (1, 2):
            spec_b = TaskSpec(rule="dmatch_23", context="source", delay=delay, seed=seed + 1000, task_cue=True)
            dg_model, dg_acc = pretrain_phase4_model(
                kind="plastic", rule="dmatch_01", hidden_size=h, delay=delay, seed=seed,
                device=device, train_steps=train_steps, dendritic_gating=True,
                dendritic_gate_rank=gate_rank, allocate_owm=False,
            )
            h_tr, _, y_tr, _ = extract_features(dg_model, spec_b, 2048, "train", device, delay=delay)
            h_va, _, y_va, _ = extract_features(dg_model, spec_b, 512, "validation", device, delay=delay)
            oracle = fit_linear_oracle(h_tr, y_tr, h_va, y_va)
            del dg_model, h_tr, y_tr, h_va, y_va
            _cleanup(device)

            ung_model, ung_acc = pretrain_phase4_model(
                kind="plastic", rule="dmatch_01", hidden_size=h, delay=delay, seed=seed,
                device=device, train_steps=train_steps, dendritic_gating=False, allocate_owm=False,
            )
            del ung_model
            _cleanup(device)

            gru_model, gru_acc = pretrain_phase4_model(
                kind="sgd", rule="dmatch_01", hidden_size=h, delay=delay, seed=seed,
                device=device, train_steps=train_steps, dendritic_gating=False,
            )
            del gru_model
            _cleanup(device)

            pretrain_by_delay[f"L{delay}"] = {
                "arnp_dg_a_val": dg_acc,
                "arnp_ungated_a_val": ung_acc,
                "gru_a_val": gru_acc,
                "linear_oracle_b_val": oracle["val_accuracy"],
                "gate_oracle_le_65pct": bool(oracle["val_accuracy"] <= 0.65),
            }

        rows.append({
            "hidden_size": h,
            "params_arnp_ungated": p_ung,
            "params_arnp_dg": p_dg,
            "params_gru": p_gru,
            "param_ratio_dg_vs_gru": p_dg / p_gru,
            "spectral_radius_mup_dg": rho_mup_dg,
            "init_gate_mean_exc": g0_exc,
            "init_gate_mean_inh": g0_inh,
            "step_norms_no_owm": norms_no_owm,
            "step_norms_owm": norms_owm,
            "pretrain": pretrain_by_delay,
        })

    pass_spectral = all(0.55 <= r["spectral_radius_mup_dg"] <= 0.80 for r in rows)
    pass_conv = all(
        r["pretrain"][k]["arnp_dg_a_val"] >= 0.95 and r["pretrain"][k]["gru_a_val"] >= 0.95
        for r in rows for k in ("L1", "L2")
    )
    pass_ungated_fail = all(
        r["pretrain"][k]["arnp_ungated_a_val"] <= 0.60
        for r in rows for k in ("L1", "L2")
    )
    pass_oracle = all(
        r["pretrain"][k]["gate_oracle_le_65pct"]
        for r in rows for k in ("L1", "L2")
    )
    return {
        "widths": list(widths),
        "gate_rank": gate_rank,
        "rows": rows,
        "gate_g0_spectral_pass": pass_spectral,
        "gate_g0_convergence_pass": pass_conv,
        "gate_g0_ungated_boundary_pass": pass_ungated_fail,
        "gate_g0_oracle_h0_pass": pass_oracle,
        "gate_g0_pass": pass_spectral and pass_conv and pass_oracle,
    }


def _run_two_task_val(
    base_state: dict[str, Tensor],
    *,
    condition: str,
    hidden_size: int,
    delay: int,
    seed: int,
    device: str,
    online_steps: int = 128,
    online_batch_size: int = 32,
    val_count: int = 256,
    gate_rank: int = 16,
) -> dict[str, Any]:
    """Run full A -> B -> A validation cycle on seed 909 from shared pretrained weights."""
    spec_a = TaskSpec(rule="dmatch_01", context="source", delay=delay, seed=seed, task_cue=True)
    spec_b = TaskSpec(rule="dmatch_23", context="source", delay=delay, seed=seed + 1000, task_cue=True)
    spec_t = TaskSpec(rule="dmatch_23", context="transfer", delay=delay, seed=seed + 1000, task_cue=True)
    spec_a2 = TaskSpec(rule="dmatch_01", context="source", delay=delay, seed=seed + 2000, task_cue=True)

    presets: dict[str, dict[str, Any]] = {
        "arnp_ungated_owm": dict(
            model="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5, owm_gamma=50.0,
            recurrent_plasticity=True, input_plasticity=True, dale_clamp=False,
            dendritic_gating=False, online_credit="1step", gate_plasticity=False, gate_lr=None,
        ),
        "head_sgd_owm_dg": dict(
            model="head_sgd", plastic_lr=0.5, online_learning_rate=0.5, owm_gamma=100.0,
            recurrent_plasticity=False, input_plasticity=False, dale_clamp=True,
            dendritic_gating=True, online_credit="1step", gate_plasticity=False, gate_lr=None,
        ),
        "arnp_dg_no_owm": dict(
            model="plastic", plastic_lr=0.2, recurrent_lr=1.5, input_lr=0.4, owm_gamma=0.0,
            recurrent_plasticity=True, input_plasticity=True, dale_clamp=False,
            dendritic_gating=True, online_credit="1step", gate_plasticity=False, gate_lr=None,
        ),
        "arnp_dg_1step_owm": dict(
            model="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5, owm_gamma=50.0,
            recurrent_plasticity=True, input_plasticity=True, dale_clamp=False,
            dendritic_gating=True, online_credit="1step", gate_plasticity=False, gate_lr=None,
        ),
        "arnp_dg_eprop_in_owm": dict(
            model="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5, owm_gamma=50.0,
            recurrent_plasticity=True, input_plasticity=True, dale_clamp=False,
            dendritic_gating=True, online_credit="eprop", gate_plasticity=False, gate_lr=None,
        ),
        "arnp_dg_eprop_in_gate_owm": dict(
            model="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5, owm_gamma=50.0,
            recurrent_plasticity=True, input_plasticity=True, dale_clamp=False,
            dendritic_gating=True, online_credit="eprop", gate_plasticity=True, gate_lr=0.3,
        ),
        "arnp_dg_eprop_in_owm_dale": dict(
            model="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5, owm_gamma=50.0,
            recurrent_plasticity=True, input_plasticity=True, dale_clamp=True,
            dendritic_gating=True, online_credit="eprop", gate_plasticity=False, gate_lr=None,
        ),
        "gru_sgd": dict(
            model="sgd", online_learning_rate=0.05, owm_gamma=0.0,
            recurrent_plasticity=False, input_plasticity=False, dale_clamp=True,
            dendritic_gating=False, online_credit="1step", gate_plasticity=False, gate_lr=None,
        ),
    }
    p = presets[condition]
    cfg = ExperimentConfig(
        protocol_version=5,
        model=p["model"],
        hidden_size=hidden_size,
        seed=seed,
        rule="dmatch_01",
        target_rule="dmatch_23",
        delay=delay,
        learning_rate=0.005,
        plastic_lr=p.get("plastic_lr", 0.5),
        online_learning_rate=p.get("online_learning_rate", 0.05),
        consolidation_rate=1.0,
        recurrent_plasticity=p["recurrent_plasticity"],
        recurrent_rule="error_3factor",
        recurrent_lr=p.get("recurrent_lr"),
        input_plasticity=p["input_plasticity"],
        input_lr=p.get("input_lr"),
        owm_gamma=p["owm_gamma"],
        online_batch_size=online_batch_size,
        normalize_input_columns=True,
        width_scaling="mup",
        ei_balanced_timescales=True,
        dale_clamp=p["dale_clamp"],
        dendritic_gating=p["dendritic_gating"],
        dendritic_gate_rank=gate_rank,
        online_credit=p["online_credit"],
        gate_plasticity=p["gate_plasticity"],
        gate_lr=p["gate_lr"],
    ).validate()

    mcfg = ModelConfig(
        kind=cfg.model,
        input_dim=DELAYED_INPUT_DIM,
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
        dale_clamp=cfg.dale_clamp,
        dendritic_gating=cfg.dendritic_gating,
        dendritic_gate_rank=gate_rank,
        online_credit=cfg.online_credit,
        gate_plasticity=cfg.gate_plasticity,
        gate_lr=cfg.gate_lr,
    )
    model = build_model(mcfg, device)
    model.load_state_dict(base_state, strict=False)
    w_rec_base = (
        model.effective_recurrent().detach().cpu().clone()
        if isinstance(model, NeuroplasticNetwork)
        else None
    )

    if isinstance(model, NeuroplasticNetwork) and cfg.owm_gamma > 0:
        consolidate_task_owm_multistep(
            model, spec_a, device=device, count=256, split="train",
            include_input=(cfg.input_plasticity or cfg.gate_plasticity),
        )

    a_base = float(evaluate(model, spec_a, val_count, device, delay=delay, split="validation")["accuracy"])

    # Phase 1 online: Task B (dmatch_23).
    model.train()
    for step in range(online_steps):
        x, y = tensors(spec_b, online_batch_size, "support", step * online_batch_size, device)
        online_update(model, x, y, cfg)
    b_after = float(evaluate(model, spec_b, val_count, device, delay=delay, split="validation")["accuracy"])
    a_after_b = float(evaluate(model, spec_a, val_count, device, delay=delay, split="validation")["accuracy"])
    t_after = float(evaluate(model, spec_t, val_count, device, delay=delay, split="validation")["accuracy"])

    if isinstance(model, NeuroplasticNetwork) and (cfg.owm_gamma > 0 or cfg.model == "plastic"):
        model.consolidate()

    # Phase 2 online: Sequential Task A re-learning (dmatch_01).
    model.train()
    for step in range(online_steps):
        x, y = tensors(spec_a2, online_batch_size, "support", step * online_batch_size, device)
        online_update(model, x, y, cfg)
    if isinstance(model, NeuroplasticNetwork) and (cfg.owm_gamma > 0 or cfg.model == "plastic"):
        model.consolidate()

    a_final = float(evaluate(model, spec_a, val_count, device, delay=delay, split="validation")["accuracy"])
    b_final = float(evaluate(model, spec_b, val_count, device, delay=delay, split="validation")["accuracy"])
    dale_int = (
        _dale_interference_ratio(model, w_rec_base, spec_a, device, delay=delay)
        if w_rec_base is not None
        else None
    )
    cl_mean = 0.25 * (b_after + a_after_b + a_final + b_final)
    res = {
        "condition": condition,
        "hidden_size": hidden_size,
        "delay": delay,
        "trainable_params": _param_count(model),
        "a_base": a_base,
        "b_after_support": b_after,
        "a_after_b": a_after_b,
        "transfer_b_ood": t_after,
        "ood_gap": t_after - b_after,
        "a_final": a_final,
        "b_final": b_final,
        "forgetting_b": b_after - b_final,
        "cl_mean_4": cl_mean,
        "dale_interference_final": dale_int,
    }
    del model
    _cleanup(device)
    return res


def audit_battery_4_1_and_selectivity(
    *,
    hidden_size: int = 256,
    delays: Sequence[int] = (1, 2),
    seed: int = 909,
    device: str = "cpu",
    train_steps: int = 400,
    online_steps: int = 128,
    gate_rank: int = 16,
) -> dict[str, Any]:
    """Fine checks 1 & 2 on seed 909 (val only): P_in selectivity + 1step vs eprop_in vs eprop_in_gate."""
    by_delay: dict[str, Any] = {}
    for delay in delays:
        spec_a = TaskSpec(rule="dmatch_01", context="source", delay=delay, seed=seed, task_cue=True)
        spec_b = TaskSpec(rule="dmatch_23", context="source", delay=delay, seed=seed + 1000, task_cue=True)

        dg_base, dg_a = pretrain_phase4_model(
            kind="plastic", rule="dmatch_01", hidden_size=hidden_size, delay=delay,
            seed=seed, device=device, train_steps=train_steps, dendritic_gating=True,
            dendritic_gate_rank=gate_rank, owm_gamma=50.0, allocate_owm=True,
        )
        assert isinstance(dg_base, NeuroplasticNetwork)
        sel = audit_input_owm_selectivity(dg_base, spec_a=spec_a, spec_b=spec_b, device=device, gamma=50.0)
        # Save clean pretrained weights without OWM buffers so every condition starts identically.
        dg_state = {
            k: v.detach().cpu().clone() for k, v in dg_base.state_dict().items()
            if not k.startswith("owm_") and not k.endswith(("_fast", "_consolidated"))
            and k not in {"plastic_updates", "consolidation_steps", "pre_ema", "pre_ema_steps"}
        }
        del dg_base
        _cleanup(device)

        ung_base, ung_a = pretrain_phase4_model(
            kind="plastic", rule="dmatch_01", hidden_size=hidden_size, delay=delay,
            seed=seed, device=device, train_steps=train_steps, dendritic_gating=False, allocate_owm=False,
        )
        ung_state = {k: v.detach().cpu().clone() for k, v in ung_base.state_dict().items()}
        del ung_base
        _cleanup(device)

        gru_base, gru_a = pretrain_phase4_model(
            kind="sgd", rule="dmatch_01", hidden_size=hidden_size, delay=delay,
            seed=seed, device=device, train_steps=train_steps, dendritic_gating=False,
        )
        gru_state = {k: v.detach().cpu().clone() for k, v in gru_base.state_dict().items()}
        del gru_base
        _cleanup(device)

        conditions: dict[str, Any] = {}
        conditions["arnp_ungated_owm"] = _run_two_task_val(
            ung_state, condition="arnp_ungated_owm", hidden_size=hidden_size, delay=delay,
            seed=seed, device=device, online_steps=online_steps, gate_rank=gate_rank,
        )
        for cond in (
            "head_sgd_owm_dg",
            "arnp_dg_no_owm",
            "arnp_dg_1step_owm",
            "arnp_dg_eprop_in_owm",
            "arnp_dg_eprop_in_gate_owm",
            "arnp_dg_eprop_in_owm_dale",
        ):
            conditions[cond] = _run_two_task_val(
                dg_state, condition=cond, hidden_size=hidden_size, delay=delay,
                seed=seed, device=device, online_steps=online_steps, gate_rank=gate_rank,
            )
        conditions["gru_sgd"] = _run_two_task_val(
            gru_state, condition="gru_sgd", hidden_size=hidden_size, delay=delay,
            seed=seed, device=device, online_steps=online_steps, gate_rank=gate_rank,
        )
        del dg_state, ung_state, gru_state
        _cleanup(device)

        by_delay[f"L{delay}"] = {
            "delay": delay,
            "pretrain_val_acc": {"arnp_dg": dg_a, "arnp_ungated": ung_a, "gru": gru_a},
            "owm_selectivity": sel,
            "conditions": conditions,
        }
    return {
        "hidden_size": hidden_size,
        "delays": list(delays),
        "train_steps": train_steps,
        "online_steps": online_steps,
        "online_batch_size": 32,
        "by_delay": by_delay,
    }


def audit_battery_4_2b_preview(
    *,
    widths: Sequence[int] = (64, 256, 1024),
    delays: Sequence[int] = (1, 2, 3),
    seed: int = 909,
    device: str = "cpu",
    train_steps: int = 400,
    online_steps: int = 128,
    gate_rank: int = 16,
) -> dict[str, Any]:
    """Quick Battery 4.2B preview across H in {64, 256, 1024} x L in {1, 2, 3} on seed 909 val."""
    grid: dict[str, Any] = {}
    for h in widths:
        grid[str(h)] = {}
        for delay in delays:
            dg_base, dg_a = pretrain_phase4_model(
                kind="plastic", rule="dmatch_01", hidden_size=h, delay=delay,
                seed=seed, device=device, train_steps=train_steps, dendritic_gating=True,
                dendritic_gate_rank=gate_rank, allocate_owm=False,
            )
            dg_state = {k: v.detach().cpu().clone() for k, v in dg_base.state_dict().items()}
            del dg_base
            _cleanup(device)

            conds: dict[str, Any] = {}
            for cond in ("head_sgd_owm_dg", "arnp_dg_1step_owm", "arnp_dg_eprop_in_owm"):
                conds[cond] = _run_two_task_val(
                    dg_state, condition=cond, hidden_size=h, delay=delay,
                    seed=seed, device=device, online_steps=online_steps, gate_rank=gate_rank,
                )
            del dg_state
            _cleanup(device)
            grid[str(h)][f"L{delay}"] = {
                "pretrain_arnp_dg_a": dg_a,
                "conditions": conds,
            }
    return {
        "widths": list(widths),
        "delays": list(delays),
        "train_steps": train_steps,
        "online_steps": online_steps,
        "grid": grid,
    }


def run_phase4_preflight(
    *,
    device: str = "auto",
    seed: int = 909,
    gate_rank: int = 16,
) -> dict[str, Any]:
    resolved_device = select_device(device)
    if resolved_device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    g0 = audit_gate_g0_phase4(widths=(64, 256, 1024), seed=seed, device=resolved_device, gate_rank=gate_rank)
    b41 = audit_battery_4_1_and_selectivity(
        hidden_size=256, delays=(1, 2), seed=seed, device=resolved_device, gate_rank=gate_rank
    )
    b42b = audit_battery_4_2b_preview(
        widths=(64, 256, 1024), delays=(1, 2, 3), seed=seed, device=resolved_device, gate_rank=gate_rank
    )

    elapsed = time.perf_counter() - started
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if resolved_device == "cuda"
        else 0.0
    )
    return {
        "protocol_target": "arnp-phase4-v1",
        "seed": seed,
        "split": "validation",
        "device": resolved_device,
        "gate_rank": gate_rank,
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "rss_end_mb": round(_rss_mb(), 2),
        "gate_g0_mup_gating": g0,
        "battery_4_1_and_selectivity": b41,
        "battery_4_2b_preview": b42b,
    }
