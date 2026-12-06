"""Pre-flight diagnostics for Phase 2: linear oracle ceiling, spectrum and OWM selectivity.

Uses only the development seed and train/validation splits — never the held-out
test split or final study seeds.
"""
from __future__ import annotations

import math
import os
from typing import Any, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from .models import ModelConfig, NeuroplasticNetwork, build_model
from .runner import present, seed_everything, select_device, tensors
from .tasks import TaskSpec


def _augment_bias(h: Tensor) -> Tensor:
    ones = torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device)
    return torch.cat((h, ones), dim=1)


@torch.no_grad()
def spectrum_diagnostics(cov: Tensor) -> dict[str, Any]:
    """Eigenvalue spectrum, participation ratio, Shannon effective rank and variance cutoffs."""
    sym = 0.5 * (cov + cov.T).detach().cpu().to(torch.float64)
    eigvals = torch.linalg.eigvalsh(sym).clamp(min=0.0).flip(0)
    dim = int(eigvals.numel())
    total = float(eigvals.sum().item())
    if total <= 0.0:
        return {
            "dim": dim,
            "trace": 0.0,
            "participation_ratio": 0.0,
            "effective_rank": 0.0,
            "k95": 0,
            "k99": 0,
            "free_dims_95": dim,
            "free_dims_99": dim,
            "max_eigenvalue": 0.0,
            "min_eigenvalue": 0.0,
            "top_eigenvalues": [0.0] * min(10, dim),
            "eigenvalues": [0.0] * dim,
        }
    probs = eigvals / total
    sq_sum = float(eigvals.square().sum().item())
    participation_ratio = (total * total) / sq_sum if sq_sum > 0 else 0.0
    pos = probs[probs > 0]
    entropy = -float((pos * pos.log()).sum().item())
    effective_rank = math.exp(entropy)
    cumsum = torch.cumsum(probs, dim=0)
    k95 = min(dim, int(torch.searchsorted(cumsum, torch.tensor(0.95, dtype=torch.float64)).item()) + 1)
    k99 = min(dim, int(torch.searchsorted(cumsum, torch.tensor(0.99, dtype=torch.float64)).item()) + 1)
    vals_list = [float(v) for v in eigvals.tolist()]
    return {
        "dim": dim,
        "trace": total,
        "participation_ratio": float(participation_ratio),
        "effective_rank": float(effective_rank),
        "k95": k95,
        "k99": k99,
        "free_dims_95": dim - k95,
        "free_dims_99": dim - k99,
        "max_eigenvalue": vals_list[0],
        "min_eigenvalue": vals_list[-1],
        "top_eigenvalues": vals_list[: min(10, dim)],
        "eigenvalues": vals_list,
    }


@torch.no_grad()
def subspace_selectivity(
    cov_cons: Tensor,
    feats_a: Tensor,
    feats_b: Tensor,
    gammas: Sequence[float] = (10.0, 50.0, 200.0),
) -> dict[str, dict[str, float]]:
    """Measure surviving energy under P(gamma) = (I + gamma * S_cons)^-1 on Task A vs Task B.

    Reports both raw surviving energy (including mean/bias shift) and centered
    within-task variance surviving energy so constant mean shifts cannot mask
    insufficient feature-level free subspace.
    """
    fa = feats_a.detach().cpu().to(torch.float64)
    fb = feats_b.detach().cpu().to(torch.float64)
    fa_c = fa - fa.mean(dim=0, keepdim=True)
    fb_c = fb - fb.mean(dim=0, keepdim=True)
    raw_ea = float(fa.square().sum().item())
    raw_eb = float(fb.square().sum().item())
    var_ea = float(fa_c.square().sum().item())
    var_eb = float(fb_c.square().sum().item())

    sym = 0.5 * (cov_cons + cov_cons.T).detach().cpu().to(torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(sym)
    eigvals = eigvals.clamp(min=0.0)
    results: dict[str, dict[str, float]] = {}
    for gamma in gammas:
        inv_diag = 1.0 / (1.0 + float(gamma) * eigvals)
        proj = (eigvecs * inv_diag.unsqueeze(0)) @ eigvecs.T
        proj = 0.5 * (proj + proj.T)
        raw_rho_a = float((fa @ proj).square().sum().item()) / max(raw_ea, 1e-12)
        raw_rho_b = float((fb @ proj).square().sum().item()) / max(raw_eb, 1e-12)
        var_rho_a = float((fa_c @ proj).square().sum().item()) / max(var_ea, 1e-12)
        var_rho_b = float((fb_c @ proj).square().sum().item()) / max(var_eb, 1e-12)
        results[str(gamma)] = {
            "raw_rho_a": raw_rho_a,
            "raw_rho_b": raw_rho_b,
            "raw_selectivity": raw_rho_b / max(raw_rho_a, 1e-12),
            "var_rho_a": var_rho_a,
            "var_rho_b": var_rho_b,
            "var_selectivity": var_rho_b / max(var_rho_a, 1e-12),
        }
    return results


def fit_linear_oracle(
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    l2_grid: Sequence[float] = (1e-4, 1e-2, 1e-1, 1.0, 10.0),
) -> dict[str, Any]:
    """Deterministic L2-regularized logistic regression ceiling via damped Newton (IRLS)."""
    xt = _augment_bias(x_train.detach().cpu().to(torch.float64))
    yt = y_train.detach().cpu().to(torch.float64)
    xv = _augment_bias(x_val.detach().cpu().to(torch.float64))
    yv = y_val.detach().cpu().to(torch.float64)
    n_train, dim_aug = xt.shape

    sweep: list[dict[str, float]] = []
    best: dict[str, float] | None = None
    for l2 in l2_grid:
        reg_diag = torch.full((dim_aug,), float(l2), dtype=torch.float64)
        reg_diag[-1] = 1e-8  # Do not shrink bias; tiny ridge keeps Hessian strictly PD.
        w = torch.zeros(dim_aug, dtype=torch.float64)

        def _objective(vec: Tensor) -> float:
            logits = xt @ vec
            data_loss = float(F.binary_cross_entropy_with_logits(logits, yt).item())
            penalty = 0.5 * float(l2) * float(vec[:-1].square().sum().item())
            return data_loss + penalty

        curr_obj = _objective(w)
        for _ in range(30):
            logits = xt @ w
            probs = torch.sigmoid(logits)
            grad = (xt.T @ (probs - yt)) / n_train
            grad[:-1].add_(w[:-1], alpha=float(l2))
            if float(grad.abs().max().item()) < 1e-9:
                break
            weights = (probs * (1.0 - probs)).clamp(min=1e-12)
            hess = (xt.T * weights.unsqueeze(0)) @ xt / n_train
            hess.diagonal().add_(reg_diag)
            step = torch.linalg.solve(hess, grad)
            alpha = 1.0
            for _ in range(12):
                cand = w - alpha * step
                cand_obj = _objective(cand)
                if cand_obj <= curr_obj + 1e-12:
                    w = cand
                    curr_obj = cand_obj
                    break
                alpha *= 0.5
            else:
                break

        train_logits = xt @ w
        val_logits = xv @ w
        row = {
            "l2": float(l2),
            "train_accuracy": float(((train_logits > 0).to(torch.float64) == yt).to(torch.float64).mean().item()),
            "val_accuracy": float(((val_logits > 0).to(torch.float64) == yv).to(torch.float64).mean().item()),
            "train_loss": float(F.binary_cross_entropy_with_logits(train_logits, yt).item()),
            "val_loss": float(F.binary_cross_entropy_with_logits(val_logits, yv).item()),
        }
        sweep.append(row)
        if best is None or (row["val_accuracy"], -row["val_loss"], row["l2"]) > (
            best["val_accuracy"], -best["val_loss"], best["l2"]
        ):
            best = row

    assert best is not None
    return {
        "best_l2": best["l2"],
        "train_accuracy": best["train_accuracy"],
        "val_accuracy": best["val_accuracy"],
        "train_loss": best["train_loss"],
        "val_loss": best["val_loss"],
        "train_count": int(n_train),
        "val_count": int(xv.shape[0]),
        "l2_sweep": sweep,
    }


@torch.no_grad()
def extract_features(
    model: NeuroplasticNetwork,
    spec: TaskSpec,
    count: int,
    split: str,
    device: str,
    delay: int = 0,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Return frozen (h_out, h_pre, y, model_accuracy) without mutating model weights."""
    was_training = model.training
    model.eval()
    h_outs, h_pres, ys = [], [], []
    correct = 0
    for offset in range(0, count, 256):
        n = min(256, count - offset)
        x, y = tensors(spec, n, split, offset, device)
        logits, state, pre_state, _, _ = present(model, x, delay)
        correct += int((logits.argmax(-1) == y).sum().item())
        h_outs.append(state["h"].detach().cpu())
        h_pres.append(pre_state["h"].detach().cpu())
        ys.append(y.detach().cpu())
    model.train(was_training)
    return torch.cat(h_outs, dim=0), torch.cat(h_pres, dim=0), torch.cat(ys, dim=0), correct / count


def _pretrain_source(
    rule: str,
    seed: int,
    device: str,
    hidden_size: int,
    train_steps: int,
    batch_size: int,
    learning_rate: float,
    delay: int,
) -> NeuroplasticNetwork:
    seed_everything(seed)
    cfg = ModelConfig(
        kind="plastic",
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        consolidation_rate=1.0,
        seed=seed,
    )
    model = build_model(cfg, device)
    assert isinstance(model, NeuroplasticNetwork)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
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
    return model


def _diagnose_pair(
    source_rule: str,
    target_rule: str,
    *,
    seed: int,
    device: str,
    hidden_size: int,
    train_steps: int,
    batch_size: int,
    learning_rate: float,
    delay: int,
    oracle_train: int,
    val_count: int,
    cov_samples: int,
    gammas: Sequence[float],
    run_oracle: bool,
) -> dict[str, Any]:
    model = _pretrain_source(
        source_rule, seed, device, hidden_size, train_steps, batch_size, learning_rate, delay
    )
    source_spec = TaskSpec(rule=source_rule, context="source", delay=delay, seed=seed, task_cue=True)
    target_spec = TaskSpec(rule=target_rule, context="source", delay=delay, seed=seed + 1000, task_cue=True)

    # Record normalized Task A covariance on train split (no validation/test leakage).
    h_out_cov, h_pre_cov, _, _ = extract_features(model, source_spec, cov_samples, "train", device, delay)
    model.observe_owm(h_out_cov.to(device), h_pre_cov.to(device))
    model.consolidate()

    h_out_a, h_pre_a, _, source_val_acc = extract_features(model, source_spec, val_count, "validation", device, delay)
    h_out_b, h_pre_b, y_b_val, target_val_acc = extract_features(model, target_spec, val_count, "validation", device, delay)

    report: dict[str, Any] = {
        "source_rule": source_rule,
        "target_rule": target_rule,
        "train_steps": train_steps,
        "batch_size": batch_size,
        "delay": delay,
        "source_val_accuracy_after_pretrain": source_val_acc,
        "target_val_accuracy_before_adapt": target_val_acc,
        "cov_samples": cov_samples,
        "owm_out_spectrum": spectrum_diagnostics(model.owm_out_cov_cons),
        "owm_rec_spectrum": spectrum_diagnostics(model.owm_rec_cov_cons),
        "owm_out_selectivity": subspace_selectivity(
            model.owm_out_cov_cons, _augment_bias(h_out_a), _augment_bias(h_out_b), gammas
        ),
        "owm_rec_selectivity": subspace_selectivity(
            model.owm_rec_cov_cons, h_pre_a, h_pre_b, gammas
        ),
    }
    if run_oracle:
        h_out_b_train, _, y_b_train, _ = extract_features(model, target_spec, oracle_train, "train", device, delay)
        report["target_linear_oracle"] = fit_linear_oracle(h_out_b_train, y_b_train, h_out_b, y_b_val)
        report["gate_h0_oracle_le_65pct"] = bool(report["target_linear_oracle"]["val_accuracy"] <= 0.65)
    return report


def run_preflight(
    *,
    device: str = "auto",
    seed: int = 909,
    hidden_size: int = 64,
    static_train_steps: int = 80,
    temporal_train_steps: int = 200,
    batch_size: int = 32,
    learning_rate: float = 0.003,
    temporal_delay: int = 0,
    oracle_train: int = 4096,
    val_count: int = 512,
    cov_samples: int = 256,
    gammas: Sequence[float] = (10.0, 50.0, 200.0),
) -> dict[str, Any]:
    """Run Phase 2 pre-flight diagnostics on dev seed only (validation split only)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    resolved_device = select_device(device)
    battery_2_1 = _diagnose_pair(
        "bit0", "bit1",
        seed=seed, device=resolved_device, hidden_size=hidden_size,
        train_steps=static_train_steps, batch_size=batch_size,
        learning_rate=learning_rate, delay=0,
        oracle_train=oracle_train, val_count=val_count,
        cov_samples=cov_samples, gammas=gammas, run_oracle=False,
    )
    battery_2_2 = _diagnose_pair(
        "match_01", "match_23",
        seed=seed, device=resolved_device, hidden_size=hidden_size,
        train_steps=temporal_train_steps, batch_size=batch_size,
        learning_rate=learning_rate, delay=temporal_delay,
        oracle_train=oracle_train, val_count=val_count,
        cov_samples=cov_samples, gammas=gammas, run_oracle=True,
    )
    return {
        "source": "real_synthetic",
        "protocol": "arnp-phase2-preflight-v1",
        "seed": seed,
        "device": resolved_device,
        "hidden_size": hidden_size,
        "validation_only_no_test_split": True,
        "owm_readout_includes_bias": True,
        "owm_normalization": "mean_covariance_per_consolidated_task",
        "gammas": [float(g) for g in gammas],
        "battery_2_1_bit0_to_bit1": battery_2_1,
        "battery_2_2_match01_to_match23": battery_2_2,
    }
