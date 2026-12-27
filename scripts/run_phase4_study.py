"""Official Phase 4 study runner (arnp-phase4-v1, protocol 5).

Executes strictly sequentially with explicit RAM/VRAM cleanup after every run,
compact final checkpoints, and canonical run IDs so shared runs between Battery 4.1
and Battery 4.2B are executed ONCE with zero duplicated compute:

- Battery 4.1 (H=256, L in {1, 2}, 7 conditions x 5 final seeds = 70 runs):
    arnp_ungated_owm, head_sgd_owm_dg, arnp_dg_no_owm, arnp_dg_1step_owm,
    arnp_dg_eprop_in_owm, gru_sgd, gru_replay
- Battery 4.2B (H in {64, 256, 1024} x L in {1, 2, 3}, 5 core conditions x 5 final seeds = 225 entries,
  sharing 50 runs with Battery 4.1 => 175 additional unique runs, 245 unique runs total):
    arnp_ungated_owm, head_sgd_owm_dg, arnp_dg_1step_owm, gru_sgd, gru_replay

All hyperparameters were locked exclusively on dev seed 909 (validation split).

Run from project root:
    .\\.venv\\Scripts\\python.exe -u scripts\\run_phase4_study.py --device cuda --battery all
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.config import ExperimentConfig
from arnp.control import atomic_json, read_json
from arnp.phase4_reporting import (
    paired_horizon_delta,
    paired_width_delta_at_delay,
    save_phase4_battery_report,
)
from arnp.runner import run_experiment, select_device
from arnp.study_runner import PROTOCOL_V5, code_hash

FINAL_SEEDS = (101, 211, 307, 401, 503)
B41_CONDITIONS = (
    "arnp_ungated_owm",
    "head_sgd_owm_dg",
    "arnp_dg_no_owm",
    "arnp_dg_1step_owm",
    "arnp_dg_eprop_in_owm",
    "gru_sgd",
    "gru_replay",
)
B42B_CONDITIONS = (
    "arnp_ungated_owm",
    "head_sgd_owm_dg",
    "arnp_dg_1step_owm",
    "gru_sgd",
    "gru_replay",
)
B42B_WIDTHS = (64, 256, 1024)
B42B_DELAYS = (1, 2, 3)

# Locked dev-909 validation hyperparameters (shared across all H and L via mup scaling).
LOCKED_PHASE4 = {
    "protocol": PROTOCOL_V5,
    "rule": "dmatch_01",
    "target_rule": "dmatch_23",
    "train_steps": 400,
    "batch_size": 32,
    "learning_rate": 0.005,
    "gate_weight_decay": 0.15,
    "colnorm_mode": "input_only",
    "support_examples": 128,
    "online_batch_size": 32,
    "query_examples": 256,
    "dendritic_gate_rank": 16,
    "conditions": {
        "arnp_ungated_owm": dict(
            model="plastic", plastic_lr=1.2, recurrent_lr=6.0, input_lr=0.8,
            recurrent_plasticity=True, input_plasticity=True,
            owm_gamma=25.0, owm_in_gamma=2.0, dale_clamp=False,
            dendritic_gating=False, online_credit="1step", gate_plasticity=False,
            replay_buffer_size=0,
        ),
        "head_sgd_owm_dg": dict(
            model="head_sgd", plastic_lr=0.5, online_learning_rate=0.5,
            recurrent_plasticity=False, input_plasticity=False,
            owm_gamma=100.0, owm_in_gamma=None, dale_clamp=True,
            dendritic_gating=True, online_credit="1step", gate_plasticity=False,
            replay_buffer_size=0,
        ),
        "arnp_dg_no_owm": dict(
            model="plastic", plastic_lr=0.4, recurrent_lr=2.5, input_lr=0.5,
            recurrent_plasticity=True, input_plasticity=True,
            owm_gamma=0.0, owm_in_gamma=None, dale_clamp=False,
            dendritic_gating=True, online_credit="1step", gate_plasticity=False,
            replay_buffer_size=0,
        ),
        "arnp_dg_1step_owm": dict(
            model="plastic", plastic_lr=1.2, recurrent_lr=6.0, input_lr=0.8,
            recurrent_plasticity=True, input_plasticity=True,
            owm_gamma=25.0, owm_in_gamma=2.0, dale_clamp=False,
            dendritic_gating=True, online_credit="1step", gate_plasticity=False,
            replay_buffer_size=0,
        ),
        "arnp_dg_eprop_in_owm": dict(
            model="plastic", plastic_lr=1.2, recurrent_lr=6.0, input_lr=0.8,
            recurrent_plasticity=True, input_plasticity=True,
            owm_gamma=25.0, owm_in_gamma=2.0, dale_clamp=False,
            dendritic_gating=True, online_credit="eprop", gate_plasticity=False,
            replay_buffer_size=0,
        ),
        "gru_sgd": dict(
            model="sgd", online_learning_rate=0.30,
            recurrent_plasticity=False, input_plasticity=False,
            owm_gamma=0.0, owm_in_gamma=None, dale_clamp=True,
            dendritic_gating=False, online_credit="1step", gate_plasticity=False,
            replay_buffer_size=0,
        ),
        "gru_replay": dict(
            model="sgd", online_learning_rate=0.50,
            recurrent_plasticity=False, input_plasticity=False,
            owm_gamma=0.0, owm_in_gamma=None, dale_clamp=True,
            dendritic_gating=False, online_credit="1step", gate_plasticity=False,
            replay_buffer_size=512,
        ),
    },
}


def _cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _canonical_run_id(h: int, delay: int, cond: str, seed: int) -> str:
    return f"phase4v1-h{h}-l{delay}-{cond}-s{seed}"


def _build_cfg(h: int, delay: int, cond: str, seed: int, device: str) -> ExperimentConfig:
    ckw = LOCKED_PHASE4["conditions"][cond]
    return ExperimentConfig(
        protocol_version=5,
        study_role="final",
        device=device,
        hidden_size=h,
        seed=seed,
        rule=LOCKED_PHASE4["rule"],
        target_rule=LOCKED_PHASE4["target_rule"],
        delay=delay,
        train_steps=LOCKED_PHASE4["train_steps"],
        batch_size=LOCKED_PHASE4["batch_size"],
        learning_rate=LOCKED_PHASE4["learning_rate"],
        gate_weight_decay=LOCKED_PHASE4["gate_weight_decay"],
        colnorm_mode=LOCKED_PHASE4["colnorm_mode"],
        support_examples=LOCKED_PHASE4["support_examples"],
        online_batch_size=LOCKED_PHASE4["online_batch_size"],
        query_examples=LOCKED_PHASE4["query_examples"],
        consolidation_rate=1.0,
        recurrent_rule="error_3factor",
        normalize_input_columns=True,
        width_scaling="mup",
        ei_balanced_timescales=True,
        dendritic_gate_rank=LOCKED_PHASE4["dendritic_gate_rank"],
        **ckw,
    ).validate()


def _run_or_load(run_id: str, cfg: ExperimentConfig, runs_root: Path, device: str) -> tuple[dict[str, Any], bool]:
    folder = runs_root / run_id
    st = read_json(folder / "status.json", {})
    if st.get("status") == "completed" and (folder / "summary.json").exists():
        return read_json(folder / "summary.json"), True
    if folder.exists():
        for child in folder.iterdir():
            if child.is_file():
                child.unlink()
    summary = run_experiment(cfg, folder, resume=False)
    _cleanup(device)
    return summary, False


def _row_from_summary(run_id: str, h: int, delay: int, cond: str, seed: int, summary: dict[str, Any]) -> dict[str, Any]:
    clamp_fin = summary.get("clamp_final") or {}
    return {
        "run_id": run_id,
        "hidden_size": h,
        "delay": delay,
        "condition": cond,
        "seed": seed,
        "trainable_parameters": summary["trainable_parameters"],
        "source_baseline": summary["baseline"]["source"]["accuracy"],
        "target_after_support": summary["after_support"]["target"]["accuracy"],
        "source_after_target": summary["after_support"]["source"]["accuracy"],
        "transfer_after_support": summary["after_support"]["transfer"]["accuracy"],
        "ood_gap": summary["ood_gap"],
        "target_final": summary["final"]["target"]["accuracy"],
        "source_final": summary["final"]["source"]["accuracy"],
        "target_forgetting": summary["target_forgetting"],
        "cl_mean_accuracy": summary["cl_mean_accuracy"],
        "dale_interference_after_support": summary.get("recurrent_dale_interference_after_support"),
        "dale_interference_final": summary.get("recurrent_dale_interference_final"),
        "hit_zero_fraction": clamp_fin.get("hit_zero_fraction"),
        "owm_out_rank_fraction": summary.get("owm_out_rank_fraction"),
        "owm_rec_rank_fraction": summary.get("owm_rec_rank_fraction"),
        "owm_in_eff_rank": summary.get("owm_in_eff_rank"),
        "reset_loss": summary["reset_loss"],
        "reload_loss": summary["reload_loss"],
        "elapsed_seconds": summary["elapsed_seconds"],
        "peak_vram_allocated_mb": summary["peak_vram_allocated_mb"],
        "peak_rss_mb": summary["timing"]["peak_rss_mb"],
        "checkpoint_size_mb": summary["checkpoint_size_mb"],
    }


METRIC_KEYS = (
    "source_baseline", "target_after_support", "source_after_target",
    "transfer_after_support", "ood_gap", "target_final", "source_final",
    "target_forgetting", "cl_mean_accuracy",
    "dale_interference_after_support", "dale_interference_final",
    "owm_out_rank_fraction", "owm_rec_rank_fraction",
    "elapsed_seconds", "peak_vram_allocated_mb", "peak_rss_mb", "checkpoint_size_mb",
)


def run_battery_4_1(device: str, runs_root: Path, reports_root: Path) -> dict[str, Any]:
    out_dir = reports_root / "battery_4_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "config_locked.json", LOCKED_PHASE4)

    plan = [(256, delay, cond, seed) for delay in (1, 2) for cond in B41_CONDITIONS for seed in FINAL_SEEDS]
    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    reused = 0
    for idx, (h, delay, cond, seed) in enumerate(plan, 1):
        run_id = _canonical_run_id(h, delay, cond, seed)
        cfg = _build_cfg(h, delay, cond, seed, device)
        summary, was_cached = _run_or_load(run_id, cfg, runs_root, device)
        reused += int(was_cached)
        row = _row_from_summary(run_id, h, delay, cond, seed, summary)
        rows.append(row)
        rss_now = psutil.Process().memory_info().rss / (1024.0 ** 2)
        tag = "CACHED" if was_cached else f"{row['elapsed_seconds']:.1f}s"
        print(
            f"[B4.1 {idx:>3}/{len(plan)}] {run_id:<44} | A0={row['source_baseline']:.3f} "
            f"B={row['target_after_support']:.3f} A_B={row['source_after_target']:.3f} "
            f"Bf={row['target_final']:.3f} OOD={row['transfer_after_support']:.3f} "
            f"CL4={row['cl_mean_accuracy']:.3f} | {tag} RSS={rss_now:.0f}MB VRAM={row['peak_vram_allocated_mb']:.0f}MB",
            flush=True,
        )

    contrasts = [
        ("arnp_dg_1step_owm", "arnp_ungated_owm"),
        ("arnp_dg_1step_owm", "head_sgd_owm_dg"),
        ("arnp_dg_1step_owm", "arnp_dg_no_owm"),
        ("arnp_dg_1step_owm", "gru_sgd"),
        ("arnp_dg_1step_owm", "gru_replay"),
        ("arnp_dg_eprop_in_owm", "arnp_dg_1step_owm"),
        ("arnp_dg_eprop_in_owm", "gru_sgd"),
        ("arnp_dg_eprop_in_owm", "gru_replay"),
    ]
    manifest = {
        "protocol": PROTOCOL_V5,
        "battery": "4.1",
        "code_sha256": code_hash(),
        "device": device,
        "n_runs": len(rows),
        "n_reused": reused,
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "max_vram_mb": max(r["peak_vram_allocated_mb"] for r in rows),
        "max_rss_mb": max(r["peak_rss_mb"] for r in rows),
        "max_reset_loss": max(abs(r["reset_loss"]) for r in rows),
        "max_reload_loss": max(abs(r["reload_loss"]) for r in rows),
        "run_ids": [r["run_id"] for r in rows],
    }
    save_phase4_battery_report(
        out_dir,
        battery="4.1",
        title="Phase 4 — Battery 4.1 (dmatch, H=256, L=1 & L=2 active distractors)",
        rows=rows,
        metric_keys=METRIC_KEYS,
        contrast_pairs=contrasts,
        conditions_order=B41_CONDITIONS,
        extra_stats={"battery": "4.1", "hidden_size": 256, "delays": [1, 2]},
        manifest=manifest,
    )
    return manifest


def run_battery_4_2b(device: str, runs_root: Path, reports_root: Path) -> dict[str, Any]:
    out_dir = reports_root / "battery_4_2b"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "config_locked.json", LOCKED_PHASE4)

    plan = [
        (h, delay, cond, seed)
        for h in B42B_WIDTHS
        for delay in B42B_DELAYS
        for cond in B42B_CONDITIONS
        for seed in FINAL_SEEDS
    ]
    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    reused = 0
    for idx, (h, delay, cond, seed) in enumerate(plan, 1):
        run_id = _canonical_run_id(h, delay, cond, seed)
        cfg = _build_cfg(h, delay, cond, seed, device)
        summary, was_cached = _run_or_load(run_id, cfg, runs_root, device)
        reused += int(was_cached)
        row = _row_from_summary(run_id, h, delay, cond, seed, summary)
        rows.append(row)
        rss_now = psutil.Process().memory_info().rss / (1024.0 ** 2)
        tag = "CACHED" if was_cached else f"{row['elapsed_seconds']:.1f}s"
        print(
            f"[B4.2B {idx:>3}/{len(plan)}] {run_id:<44} | A0={row['source_baseline']:.3f} "
            f"B={row['target_after_support']:.3f} A_B={row['source_after_target']:.3f} "
            f"Bf={row['target_final']:.3f} OOD={row['transfer_after_support']:.3f} "
            f"CL4={row['cl_mean_accuracy']:.3f} | {tag} RSS={rss_now:.0f}MB VRAM={row['peak_vram_allocated_mb']:.0f}MB",
            flush=True,
        )

    stats: dict[str, Any] = {
        "h4c_horizon_delta_l1_to_l3": {},
        "h4c_width_gain_64_to_1024": {},
        "h4d_ood_width_gain_64_to_1024": {},
    }
    for cond in B42B_CONDITIONS:
        stats["h4c_horizon_delta_l1_to_l3"][cond] = {
            str(h): paired_horizon_delta(rows, cond, h, "cl_mean_accuracy", 1, 3)
            for h in B42B_WIDTHS
        }
        stats["h4c_width_gain_64_to_1024"][cond] = {
            f"L{d}": {
                "target_after_support": paired_width_delta_at_delay(rows, cond, d, "target_after_support", 64, 1024),
                "cl_mean_accuracy": paired_width_delta_at_delay(rows, cond, d, "cl_mean_accuracy", 64, 1024),
            }
            for d in B42B_DELAYS
        }
        stats["h4d_ood_width_gain_64_to_1024"][cond] = {
            f"L{d}": paired_width_delta_at_delay(rows, cond, d, "transfer_after_support", 64, 1024)
            for d in B42B_DELAYS
        }

    contrasts = [
        ("arnp_dg_1step_owm", "arnp_ungated_owm"),
        ("arnp_dg_1step_owm", "head_sgd_owm_dg"),
        ("arnp_dg_1step_owm", "gru_sgd"),
        ("arnp_dg_1step_owm", "gru_replay"),
    ]
    manifest = {
        "protocol": PROTOCOL_V5,
        "battery": "4.2B",
        "code_sha256": code_hash(),
        "device": device,
        "n_runs": len(rows),
        "n_reused": reused,
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "max_vram_mb": max(r["peak_vram_allocated_mb"] for r in rows),
        "max_rss_mb": max(r["peak_rss_mb"] for r in rows),
        "max_reset_loss": max(abs(r["reset_loss"]) for r in rows),
        "max_reload_loss": max(abs(r["reload_loss"]) for r in rows),
        "run_ids": [r["run_id"] for r in rows],
    }
    save_phase4_battery_report(
        out_dir,
        battery="4.2B",
        title="Phase 4 — Battery 4.2B (Width H=64..1024 x Active Distractors L=1..3)",
        rows=rows,
        metric_keys=METRIC_KEYS,
        contrast_pairs=contrasts,
        conditions_order=B42B_CONDITIONS,
        extra_stats=stats,
        manifest=manifest,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official Phase 4 study (arnp-phase4-v1)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--battery", choices=["all", "4.1", "4.2b"], default="all")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--reports-root", type=Path, default=ROOT / "reports" / "phase4_study")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"=== ARNP Phase 4 Official Study ({PROTOCOL_V5}) | device={device} ===", flush=True)
    manifests: dict[str, Any] = {}
    if args.battery in ("all", "4.1"):
        manifests["battery_4_1"] = run_battery_4_1(device, args.runs_root, args.reports_root)
    if args.battery in ("all", "4.2b"):
        manifests["battery_4_2b"] = run_battery_4_2b(device, args.runs_root, args.reports_root)
    unique_ids = sorted({rid for m in manifests.values() for rid in m["run_ids"]})
    print(
        f"Phase 4 study completed ({len(unique_ids)} unique runs): "
        + str({k: (v["n_runs"], f"reused={v['n_reused']}", f"{v['total_elapsed_seconds']}s") for k, v in manifests.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
