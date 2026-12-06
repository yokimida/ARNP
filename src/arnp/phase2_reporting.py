"""Reporting for Phase 2 (protocol 3) batteries 2.1 and 2.2."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
from plotly.io import to_html

from .control import atomic_json, read_json
from .study_runner import PROTOCOL_V3


def condition_label(cfg: dict) -> str:
    if cfg["model"] == "sgd":
        return "gru60_replay" if cfg.get("replay_buffer_size", 0) > 0 else "gru60_sgd"
    if cfg["model"] == "head_sgd":
        return "head_sgd_owm" if cfg.get("owm_gamma", 0.0) > 0 else "head_sgd"
    if cfg["model"] == "plastic":
        rec = bool(cfg.get("recurrent_plasticity", True))
        inp = bool(cfg.get("input_plasticity", False))
        owm = float(cfg.get("owm_gamma", 0.0)) > 0
        if inp and rec:
            return "arnp_full_owm" if owm else "arnp_full_no_owm"
        if rec and not inp:
            return "arnp_owm" if (cfg["rule"] == "bit0" and owm) else (
                "arnp_no_owm" if cfg["rule"] == "bit0" else "arnp_rec_only"
            )
        if inp and not rec:
            return "arnp_in_only"
        return "arnp_head_owm" if owm else "arnp_head"
    return cfg["model"]


def generate_battery(root: Path, output: Path, prefix: str, contrasts: list[tuple[str, str]], title: str) -> str:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    provenance = set()
    for folder in sorted(Path(root).glob(f"{prefix}-final-*")):
        summary, cfg, meta = (read_json(folder / f"{name}.json") for name in ("summary", "config", "metadata"))
        if not summary or summary.get("protocol") != PROTOCOL_V3:
            continue
        provenance.add((
            meta["code_sha256"], cfg["train_steps"], cfg["batch_size"],
            cfg["support_examples"], cfg["online_batch_size"], cfg["query_examples"],
            cfg["rule"], cfg["target_rule"], cfg["delay"], cfg.get("normalize_input_columns", False),
        ))
        cond = condition_label(cfg)
        row = {
            "run_id": folder.name, "condition": cond, "seed": cfg["seed"],
            "parameters": meta["parameters"], "total_learned_values": meta["total_learned_values"],
            "owm_buffer_values": meta.get("owm_buffer_values", 0),
            "online_rate": cfg["online_learning_rate"], "plastic_rate": cfg["plastic_lr"],
            "recurrent_lr": cfg.get("recurrent_lr"), "input_lr": cfg.get("input_lr"),
            "owm_gamma": cfg.get("owm_gamma", 0.0), "replay_buffer_size": cfg.get("replay_buffer_size", 0),
            "recurrent_dale_interference_after_support": summary.get("recurrent_dale_interference_after_support"),
            "recurrent_dale_interference_final": summary.get("recurrent_dale_interference_final"),
            **{k: summary[k] for k in (
                "adaptation_gain", "retention", "transfer", "transfer_gain",
                "reset_loss", "reload_loss", "target_forgetting", "source_loss_after_target",
                "source_forgetting", "cl_mean_accuracy", "experiences_to_80_three_checks",
                "elapsed_seconds", "peak_vram_allocated_mb",
            )},
            **summary["timing"], **summary["connections"],
        }
        for phase in ("baseline", "after_support", "reset", "reload", "consolidate", "final"):
            for task, measurements in summary[phase].items():
                row.update({f"{phase}_{task}_{name}": value for name, value in measurements.items()})
        for fraction, branch in summary.get("consolidation_erase_branches", {}).items():
            for key, value in branch.items():
                row[f"erase_{fraction}_{key}"] = value
        rows.append(row)
        metrics = pd.read_csv(folder / "metrics.csv")
        metrics["condition"], metrics["seed"] = cond, cfg["seed"]
        curves.append(metrics)

    if len(provenance) > 1:
        raise ValueError(f"No mezclar código, datos o presupuestos diferentes en {prefix}")
    frame = pd.DataFrame(rows)
    if frame.empty:
        return f"Sin corridas finales completas para {prefix}."
    frame.to_csv(output / "summary.csv", index=False)

    measures = [
        "baseline_source_accuracy", "after_support_target_accuracy", "after_support_source_accuracy",
        "after_support_transfer_accuracy", "final_target_accuracy", "final_source_accuracy",
        "target_forgetting", "source_loss_after_target", "source_forgetting",
        "cl_mean_accuracy", "reset_loss", "reload_loss",
        "recurrent_dale_interference_after_support", "recurrent_dale_interference_final",
        "elapsed_seconds", "peak_rss_mb", "peak_vram_allocated_mb",
    ]
    available = [m for m in measures if m in frame.columns]
    aggregate = frame.groupby("condition")[available].agg(["mean", "std", "min", "max", "count"])
    aggregate.to_csv(output / "aggregate.csv")

    paired = []
    for left, right in contrasts:
        a = frame[frame.condition == left].set_index("seed")
        b = frame[frame.condition == right].set_index("seed")
        for seed in a.index.intersection(b.index):
            paired.append({
                "contrast": f"{left} - {right}", "seed": int(seed),
                "after_support_target_diff": float(a.loc[seed, "after_support_target_accuracy"] - b.loc[seed, "after_support_target_accuracy"]),
                "after_support_source_diff": float(a.loc[seed, "after_support_source_accuracy"] - b.loc[seed, "after_support_source_accuracy"]),
                "final_target_diff": float(a.loc[seed, "final_target_accuracy"] - b.loc[seed, "final_target_accuracy"]),
                "target_forgetting_diff": float(a.loc[seed, "target_forgetting"] - b.loc[seed, "target_forgetting"]),
                "cl_mean_diff": float(a.loc[seed, "cl_mean_accuracy"] - b.loc[seed, "cl_mean_accuracy"]),
            })
    pd.DataFrame(paired).to_csv(output / "paired.csv", index=False)

    all_curves = pd.concat(curves, ignore_index=True)
    all_curves.to_csv(output / "curves.csv", index=False)

    figures = []
    for phase in ("support", "sequential"):
        subset = all_curves[all_curves.phase == phase].copy()
        if subset.empty:
            continue
        fig = px.line(subset, x="experiences", y="accuracy", color="condition", line_group="seed",
                      hover_data=["seed", "split"], title=f"{title} · {phase} · cada línea es una semilla")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        figures.append(fig)
    endpoint_rows = [
        {"condition": r["condition"], "seed": r["seed"], "phase": phase, "accuracy": r[f"{phase}_target_accuracy"]}
        for r in rows for phase in ("baseline", "after_support", "reset", "reload", "consolidate", "final")
    ]
    figures.append(px.line(pd.DataFrame(endpoint_rows), x="phase", y="accuracy", color="condition",
                           line_group="seed", markers=True, title=f"{title} · regla nueva en cada punto"))
    html = f'<!doctype html><meta charset="utf-8"><title>{title}</title><h1>{title}</h1>'
    for i, fig in enumerate(figures):
        html += to_html(fig, include_plotlyjs=(i == 0), full_html=False)
    (output / "curves.html").write_text(html, encoding="utf-8")

    atomic_json(output / "verification_manifest.json", {
        "source": "real_synthetic", "protocol": PROTOCOL_V3, "prefix": prefix,
        "completed_final_runs": len(rows),
        "seeds_by_condition": frame.groupby("condition").seed.apply(list).to_dict(),
        "provenance_groups": [list(p) for p in provenance], "report_schema": 2,
    })
    return str(output / "curves.html")


def generate_all(root: Path, report_root: Path) -> dict[str, str]:
    report_root = Path(report_root)
    b21 = generate_battery(
        root, report_root / "battery_2_1", "phase2v1-b21",
        contrasts=[
            ("arnp_owm", "arnp_no_owm"),
            ("head_sgd_owm", "head_sgd"),
            ("arnp_owm", "head_sgd_owm"),
            ("arnp_owm", "gru60_sgd"),
            ("arnp_owm", "gru60_replay"),
        ],
        title="ARNP Fase 2 · Batería 2.1 (bit0 -> bit1 -> bit0)",
    )
    b22 = generate_battery(
        root, report_root / "battery_2_2", "phase2v1-b22",
        contrasts=[
            ("arnp_rec_only", "head_sgd"),
            ("arnp_in_only", "head_sgd"),
            ("arnp_full_no_owm", "head_sgd"),
            ("arnp_full_owm", "head_sgd_owm"),
            ("arnp_full_owm", "arnp_full_no_owm"),
            ("arnp_full_owm", "gru60_sgd"),
            ("arnp_full_owm", "gru60_replay"),
        ],
        title="ARNP Fase 2 · Batería 2.2 (match_01 -> match_23 -> match_01)",
    )
    return {"battery_2_1": b21, "battery_2_2": b22}
