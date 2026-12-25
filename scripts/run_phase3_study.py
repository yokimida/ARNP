"""Official Phase 3 scaling study runner (arnp-phase3-v1, protocol 4).

Executes strictly sequentially with explicit RAM/VRAM cleanup after every run and
compact final checkpoints (no optimizer state or redundant snapshots):
- Battery 3.1 (seq_xor8, K=8 sequential pairwise-XOR tasks without replay):
  - H in {64, 128, 256, 512, 1024} x 5 final seeds (101, 211, 307, 401, 503) x 6 conditions
    (head_sgd_owm, arnp_no_owm, arnp_rec_owm_dale, arnp_rec_owm_nodale, gru_sgd, gru_replay)
  - Stretch point H=2048 x 3 seeds (101, 211, 307) x 4 core conditions
    (head_sgd_owm, arnp_rec_owm_dale, arnp_rec_owm_nodale, gru_sgd)
- Battery 3.2 (dmatch_delay0, d=8 bits, D=16, N=4096 B=32):
  - H in {64, 128, 256, 512, 1024} x 5 final seeds x 6 conditions
    (head_sgd_owm, arnp_full_no_owm, arnp_full_owm_dale, arnp_full_owm_nodale, gru_sgd, gru_replay)

All hyperparameters were locked exclusively on dev seed 909 (validation split).

Run from project root:
    .\\.venv\\Scripts\\python.exe -u scripts\\run_phase3_study.py --device cuda --battery all
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
from pathlib import Path
import sys
import time
from typing import Any

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.config import ExperimentConfig
from arnp.control import atomic_json, read_json
from arnp.phase3_reporting import (
    fit_power_law_decay,
    paired_width_gain,
    save_battery_report,
    spearman_rho,
    transition_vs_linear_test,
)
from arnp.runner import run_experiment, select_device
from arnp.study_runner import PROTOCOL_V4, code_hash
from arnp.tasks import SEQ_XOR8_RULES

FINAL_SEEDS = (101, 211, 307, 401, 503)
STRETCH_SEEDS = (101, 211, 307)
CORE_WIDTHS = (64, 128, 256, 512, 1024)
B31_CONDITIONS = (
    "head_sgd_owm", "arnp_no_owm", "arnp_rec_owm_dale",
    "arnp_rec_owm_nodale", "gru_sgd", "gru_replay",
)
B31_STRETCH_CONDITIONS = (
    "head_sgd_owm", "arnp_rec_owm_dale", "arnp_rec_owm_nodale", "gru_sgd",
)
B32_CONDITIONS = (
    "head_sgd_owm", "arnp_full_no_owm", "arnp_full_owm_dale",
    "arnp_full_owm_nodale", "gru_sgd", "gru_replay",
)

# Locked dev-909 validation hyperparameters (shared across all H via mup width scaling).
LOCKED_B31 = {
    "chain_rules": ",".join(SEQ_XOR8_RULES),
    "train_steps": 150,
    "batch_size": 32,
    "learning_rate": 0.005,
    "support_examples": 32,
    "online_batch_size": 32,
    "query_examples": 256,
    "conditions": {
        "head_sgd_owm": dict(model="head_sgd", plastic_lr=0.6, online_learning_rate=0.6,
                             recurrent_plasticity=False, input_plasticity=False, owm_gamma=100.0, dale_clamp=True),
        "arnp_no_owm": dict(model="plastic", plastic_lr=0.4, recurrent_lr=2.5,
                            recurrent_plasticity=True, input_plasticity=False, owm_gamma=0.0, dale_clamp=True),
        "arnp_rec_owm_dale": dict(model="plastic", plastic_lr=0.6, recurrent_lr=3.0,
                                  recurrent_plasticity=True, input_plasticity=False, owm_gamma=100.0, dale_clamp=True),
        "arnp_rec_owm_nodale": dict(model="plastic", plastic_lr=0.6, recurrent_lr=3.0,
                                    recurrent_plasticity=True, input_plasticity=False, owm_gamma=100.0, dale_clamp=False),
        "gru_sgd": dict(model="sgd", online_learning_rate=0.10, replay_buffer_size=0, owm_gamma=0.0, dale_clamp=True),
        "gru_replay": dict(model="sgd", online_learning_rate=0.30, replay_buffer_size=256, owm_gamma=0.0, dale_clamp=True),
    },
}

LOCKED_B32 = {
    "rule": "dmatch_01",
    "target_rule": "dmatch_23",
    "delay": 0,
    "train_steps": 400,
    "batch_size": 32,
    "learning_rate": 0.005,
    "support_examples": 128,
    "online_batch_size": 32,
    "query_examples": 256,
    "conditions": {
        "head_sgd_owm": dict(model="head_sgd", plastic_lr=0.5, online_learning_rate=0.5,
                             recurrent_plasticity=False, input_plasticity=False, owm_gamma=100.0, dale_clamp=True),
        "arnp_full_no_owm": dict(model="plastic", plastic_lr=0.2, recurrent_lr=1.5, input_lr=0.4,
                                 recurrent_plasticity=True, input_plasticity=True, owm_gamma=0.0, dale_clamp=True),
        "arnp_full_owm_dale": dict(model="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5,
                                   recurrent_plasticity=True, input_plasticity=True, owm_gamma=50.0, dale_clamp=True),
        "arnp_full_owm_nodale": dict(model="plastic", plastic_lr=0.6, recurrent_lr=2.5, input_lr=0.5,
                                     recurrent_plasticity=True, input_plasticity=True, owm_gamma=50.0, dale_clamp=False),
        "gru_sgd": dict(model="sgd", online_learning_rate=0.05, replay_buffer_size=0, owm_gamma=0.0, dale_clamp=True),
        "gru_replay": dict(model="sgd", online_learning_rate=0.30, replay_buffer_size=512, owm_gamma=0.0, dale_clamp=True),
    },
}


def _cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_or_load(run_id: str, cfg: ExperimentConfig, runs_root: Path, device: str) -> dict[str, Any]:
    folder = runs_root / run_id
    st = read_json(folder / "status.json", {})
    if st.get("status") == "completed" and (folder / "summary.json").exists():
        return read_json(folder / "summary.json")
    if folder.exists():
        # Clean partial/failed attempt cleanly before fresh run.
        for child in folder.iterdir():
            if child.is_file():
                child.unlink()
    summary = run_experiment(cfg, folder, resume=False)
    _cleanup(device)
    return summary


def run_battery_3_1(device: str, runs_root: Path, reports_root: Path, include_stretch: bool = True) -> dict[str, Any]:
    out_dir = reports_root / "battery_3_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "config_locked.json", LOCKED_B31)

    plan: list[tuple[int, str, int]] = []
    for h in CORE_WIDTHS:
        for cond in B31_CONDITIONS:
            for seed in FINAL_SEEDS:
                plan.append((h, cond, seed))
    if include_stretch:
        for cond in B31_STRETCH_CONDITIONS:
            for seed in STRETCH_SEEDS:
                plan.append((2048, cond, seed))

    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for idx, (h, cond, seed) in enumerate(plan, 1):
        ckw = LOCKED_B31["conditions"][cond]
        cfg = ExperimentConfig(
            protocol_version=4,
            study_role="final",
            device=device,
            hidden_size=h,
            seed=seed,
            rule=SEQ_XOR8_RULES[0],
            target_rule=SEQ_XOR8_RULES[-1],
            chain_rules=LOCKED_B31["chain_rules"],
            delay=0,
            train_steps=LOCKED_B31["train_steps"],
            batch_size=LOCKED_B31["batch_size"],
            learning_rate=LOCKED_B31["learning_rate"],
            support_examples=LOCKED_B31["support_examples"],
            online_batch_size=LOCKED_B31["online_batch_size"],
            query_examples=LOCKED_B31["query_examples"],
            consolidation_rate=1.0,
            recurrent_rule="error_3factor",
            normalize_input_columns=True,
            width_scaling="mup",
            ei_balanced_timescales=True,
            **ckw,
        ).validate()
        run_id = f"phase3v1-b31-h{h}-{cond}-s{seed}"
        summary = _run_or_load(run_id, cfg, runs_root, device)
        row = {
            "run_id": run_id,
            "hidden_size": h,
            "condition": cond,
            "seed": seed,
            "is_stretch": int(h == 2048),
            "task0_source_baseline": summary["task0_source_baseline"],
            "final_mean_accuracy": summary["final_mean_accuracy"],
            "mean_acquisition_accuracy": summary["mean_acquisition_accuracy"],
            "k85_retained": summary["k85_retained"],
            "mean_forgetting": summary["mean_forgetting"],
            "transfer_mean_accuracy": summary["transfer_mean_accuracy"],
            "owm_out_eff_rank": summary.get("owm_out_eff_rank"),
            "owm_out_rank_fraction": summary.get("owm_out_rank_fraction"),
            "owm_rec_eff_rank": summary.get("owm_rec_eff_rank"),
            "owm_rec_rank_fraction": summary.get("owm_rec_rank_fraction"),
            "dale_interference_final": summary.get("dale_interference_final"),
            "dale_interference_mean": summary.get("dale_interference_mean"),
            "hit_zero_fraction": summary.get("hit_zero_fraction"),
            "hit_upper_fraction": summary.get("hit_upper_fraction"),
            "reset_loss": summary["reset_loss"],
            "reload_loss": summary["reload_loss"],
            "parameters": summary["parameters"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "peak_vram_allocated_mb": summary["peak_vram_allocated_mb"],
            "peak_rss_mb": summary["timing"]["peak_rss_mb"],
            "checkpoint_size_mb": summary["checkpoint_size_mb"],
        }
        rows.append(row)
        rss_now = psutil.Process().memory_info().rss / (1024.0 ** 2)
        print(
            f"[B3.1 {idx:>3}/{len(plan)}] {run_id:<44} | Final8={row['final_mean_accuracy']:.3f} "
            f"Acq={row['mean_acquisition_accuracy']:.3f} K85={row['k85_retained']}/8 "
            f"Fgt={row['mean_forgetting']:.3f} Dale={row['dale_interference_final'] or 0.0:.3f} | "
            f"{row['elapsed_seconds']:.1f}s RSS={rss_now:.0f}MB VRAM={row['peak_vram_allocated_mb']:.0f}MB",
            flush=True,
        )

    # Compute preregistered H3a, H3b, H3d scaling statistics on core widths 64..1024 (5 seeds).
    core_rows = [r for r in rows if r["hidden_size"] in CORE_WIDTHS]
    stats: dict[str, Any] = {"h3a_scaling": {}, "h3b_dale_power_law": {}, "h3d_transfer_gain": {}}
    for cond in B31_CONDITIONS:
        c_rows = [r for r in core_rows if r["condition"] == cond]
        means_by_w = [
            sum(r["final_mean_accuracy"] for r in c_rows if r["hidden_size"] == w) / len(FINAL_SEEDS)
            for w in CORE_WIDTHS
        ]
        stats["h3a_scaling"][cond] = {
            "spearman_rho_final8": spearman_rho(list(CORE_WIDTHS), means_by_w),
            "paired_gain_64_to_1024_final8": paired_width_gain(core_rows, cond, "final_mean_accuracy", 64, 1024),
            "paired_gain_64_to_1024_k85": paired_width_gain(core_rows, cond, "k85_retained", 64, 1024),
            "paired_gain_64_to_1024_acq": paired_width_gain(core_rows, cond, "mean_acquisition_accuracy", 64, 1024),
        }
        stats["h3d_transfer_gain"][cond] = paired_width_gain(core_rows, cond, "transfer_mean_accuracy", 64, 1024)
        if cond in ("arnp_rec_owm_dale", "arnp_rec_owm_nodale", "arnp_no_owm"):
            dale_means = [
                sum(r["dale_interference_final"] for r in c_rows if r["hidden_size"] == w) / len(FINAL_SEEDS)
                for w in CORE_WIDTHS
            ]
            stats["h3b_dale_power_law"][cond] = {
                "means_by_width": {str(w): m for w, m in zip(CORE_WIDTHS, dale_means)},
                **fit_power_law_decay(list(CORE_WIDTHS), dale_means),
            }

    widths_all = list(CORE_WIDTHS) + ([2048] if include_stretch else [])
    metric_keys = (
        "task0_source_baseline", "final_mean_accuracy", "mean_acquisition_accuracy",
        "k85_retained", "mean_forgetting", "transfer_mean_accuracy",
        "owm_out_rank_fraction", "owm_rec_rank_fraction",
        "dale_interference_final", "hit_zero_fraction", "hit_upper_fraction",
        "elapsed_seconds", "peak_vram_allocated_mb", "peak_rss_mb", "checkpoint_size_mb",
    )
    contrasts = [
        ("arnp_rec_owm_nodale", "head_sgd_owm"),
        ("arnp_rec_owm_nodale", "arnp_rec_owm_dale"),
        ("arnp_rec_owm_nodale", "arnp_no_owm"),
        ("arnp_rec_owm_nodale", "gru_sgd"),
        ("arnp_rec_owm_nodale", "gru_replay"),
        ("arnp_rec_owm_dale", "head_sgd_owm"),
        ("arnp_rec_owm_dale", "gru_sgd"),
    ]
    manifest = {
        "protocol": PROTOCOL_V4,
        "battery": "3.1",
        "code_sha256": code_hash(),
        "device": device,
        "n_runs": len(rows),
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "max_vram_mb": max(r["peak_vram_allocated_mb"] for r in rows),
        "max_rss_mb": max(r["peak_rss_mb"] for r in rows),
        "max_reset_loss": max(abs(r["reset_loss"]) for r in rows),
        "max_reload_loss": max(abs(r["reload_loss"]) for r in rows),
        "run_ids": [r["run_id"] for r in rows],
    }
    save_battery_report(
        out_dir,
        title="Phase 3 — Battery 3.1 (seq_xor8, K=8 sequential tasks without replay)",
        rows=rows,
        metric_keys=metric_keys,
        contrast_pairs=contrasts,
        primary_metric="final_mean_accuracy",
        primary_label="Final 8-task mean test accuracy",
        conditions_order=B31_CONDITIONS,
        widths=widths_all,
        extra_stats=stats,
        manifest=manifest,
    )
    return manifest


def run_battery_3_2(device: str, runs_root: Path, reports_root: Path) -> dict[str, Any]:
    out_dir = reports_root / "battery_3_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "config_locked.json", LOCKED_B32)

    plan: list[tuple[int, str, int]] = []
    for h in CORE_WIDTHS:
        for cond in B32_CONDITIONS:
            for seed in FINAL_SEEDS:
                plan.append((h, cond, seed))

    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for idx, (h, cond, seed) in enumerate(plan, 1):
        ckw = LOCKED_B32["conditions"][cond]
        cfg = ExperimentConfig(
            protocol_version=4,
            study_role="final",
            device=device,
            hidden_size=h,
            seed=seed,
            rule=LOCKED_B32["rule"],
            target_rule=LOCKED_B32["target_rule"],
            delay=LOCKED_B32["delay"],
            train_steps=LOCKED_B32["train_steps"],
            batch_size=LOCKED_B32["batch_size"],
            learning_rate=LOCKED_B32["learning_rate"],
            support_examples=LOCKED_B32["support_examples"],
            online_batch_size=LOCKED_B32["online_batch_size"],
            query_examples=LOCKED_B32["query_examples"],
            consolidation_rate=1.0,
            recurrent_rule="error_3factor",
            normalize_input_columns=True,
            width_scaling="mup",
            ei_balanced_timescales=True,
            **ckw,
        ).validate()
        run_id = f"phase3v1-b32-h{h}-{cond}-s{seed}"
        summary = _run_or_load(run_id, cfg, runs_root, device)
        clamp_fin = summary.get("clamp_final") or {}
        row = {
            "run_id": run_id,
            "hidden_size": h,
            "condition": cond,
            "seed": seed,
            "source_baseline": summary["baseline"]["source"]["accuracy"],
            "target_after_support": summary["after_support"]["target"]["accuracy"],
            "source_after_target": summary["after_support"]["source"]["accuracy"],
            "transfer_after_support": summary["after_support"]["transfer"]["accuracy"],
            "target_final": summary["final"]["target"]["accuracy"],
            "source_final": summary["final"]["source"]["accuracy"],
            "target_forgetting": summary["target_forgetting"],
            "cl_mean_accuracy": summary["cl_mean_accuracy"],
            "dale_interference_after_support": summary.get("recurrent_dale_interference_after_support"),
            "dale_interference_final": summary.get("recurrent_dale_interference_final"),
            "hit_zero_fraction": clamp_fin.get("hit_zero_fraction"),
            "hit_upper_fraction": clamp_fin.get("hit_upper_fraction"),
            "owm_out_rank_fraction": summary.get("owm_out_rank_fraction"),
            "owm_rec_rank_fraction": summary.get("owm_rec_rank_fraction"),
            "reset_loss": summary["reset_loss"],
            "reload_loss": summary["reload_loss"],
            "parameters": summary["parameters"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "peak_vram_allocated_mb": summary["peak_vram_allocated_mb"],
            "peak_rss_mb": summary["timing"]["peak_rss_mb"],
            "checkpoint_size_mb": summary["checkpoint_size_mb"],
        }
        rows.append(row)
        rss_now = psutil.Process().memory_info().rss / (1024.0 ** 2)
        print(
            f"[B3.2 {idx:>3}/{len(plan)}] {run_id:<44} | B_sup={row['target_after_support']:.3f} "
            f"A_sup={row['source_after_target']:.3f} B_fin={row['target_final']:.3f} "
            f"CL4={row['cl_mean_accuracy']:.3f} | {row['elapsed_seconds']:.1f}s "
            f"RSS={rss_now:.0f}MB VRAM={row['peak_vram_allocated_mb']:.0f}MB",
            flush=True,
        )

    # Preregistered H3c transition vs smooth scaling tests and H3d OOD transfer tests.
    stats: dict[str, Any] = {"h3c_target_support_transition": {}, "h3c_cl_mean_transition": {}, "h3d_transfer_gain": {}}
    for cond in B32_CONDITIONS:
        c_rows = [r for r in rows if r["condition"] == cond]
        pts_b = [(r["hidden_size"], r["target_after_support"]) for r in c_rows]
        pts_cl = [(r["hidden_size"], r["cl_mean_accuracy"]) for r in c_rows]
        stats["h3c_target_support_transition"][cond] = {
            **transition_vs_linear_test(pts_b, CORE_WIDTHS),
            "paired_gain_64_to_1024": paired_width_gain(rows, cond, "target_after_support", 64, 1024),
        }
        stats["h3c_cl_mean_transition"][cond] = {
            **transition_vs_linear_test(pts_cl, CORE_WIDTHS),
            "paired_gain_64_to_1024": paired_width_gain(rows, cond, "cl_mean_accuracy", 64, 1024),
        }
        stats["h3d_transfer_gain"][cond] = paired_width_gain(rows, cond, "transfer_after_support", 64, 1024)

    metric_keys = (
        "source_baseline", "target_after_support", "source_after_target",
        "transfer_after_support", "target_final", "source_final",
        "target_forgetting", "cl_mean_accuracy",
        "dale_interference_after_support", "dale_interference_final",
        "hit_zero_fraction", "owm_out_rank_fraction", "owm_rec_rank_fraction",
        "elapsed_seconds", "peak_vram_allocated_mb", "peak_rss_mb", "checkpoint_size_mb",
    )
    contrasts = [
        ("arnp_full_owm_nodale", "head_sgd_owm"),
        ("arnp_full_owm_nodale", "arnp_full_owm_dale"),
        ("arnp_full_owm_nodale", "arnp_full_no_owm"),
        ("arnp_full_owm_nodale", "gru_sgd"),
        ("arnp_full_owm_nodale", "gru_replay"),
        ("arnp_full_owm_dale", "head_sgd_owm"),
        ("arnp_full_owm_dale", "gru_sgd"),
        ("arnp_full_owm_dale", "gru_replay"),
    ]
    manifest = {
        "protocol": PROTOCOL_V4,
        "battery": "3.2",
        "code_sha256": code_hash(),
        "device": device,
        "n_runs": len(rows),
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "max_vram_mb": max(r["peak_vram_allocated_mb"] for r in rows),
        "max_rss_mb": max(r["peak_rss_mb"] for r in rows),
        "max_reset_loss": max(abs(r["reset_loss"]) for r in rows),
        "max_reload_loss": max(abs(r["reload_loss"]) for r in rows),
        "run_ids": [r["run_id"] for r in rows],
    }
    save_battery_report(
        out_dir,
        title="Phase 3 — Battery 3.2 (dmatch_delay0, d=8 bits, N=4096 B=32)",
        rows=rows,
        metric_keys=metric_keys,
        contrast_pairs=contrasts,
        primary_metric="cl_mean_accuracy",
        primary_label="Continual Learning 4-point mean test accuracy",
        conditions_order=B32_CONDITIONS,
        widths=CORE_WIDTHS,
        extra_stats=stats,
        manifest=manifest,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official Phase 3 scaling study (arnp-phase3-v1)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--battery", choices=["all", "3.1", "3.2"], default="all")
    parser.add_argument("--skip-stretch", action="store_true", help="Skip H=2048 stretch point in Battery 3.1")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--reports-root", type=Path, default=ROOT / "reports" / "phase3_study")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"=== ARNP Phase 3 Official Study ({PROTOCOL_V4}) | device={device} ===", flush=True)
    manifests: dict[str, Any] = {}
    if args.battery in ("all", "3.1"):
        manifests["battery_3_1"] = run_battery_3_1(
            device, args.runs_root, args.reports_root, include_stretch=not args.skip_stretch
        )
    if args.battery in ("all", "3.2"):
        manifests["battery_3_2"] = run_battery_3_2(device, args.runs_root, args.reports_root)
    print("Phase 3 study completed:", {k: (v["n_runs"], f"{v['total_elapsed_seconds']}s") for k, v in manifests.items()}, flush=True)


if __name__ == "__main__":
    main()
