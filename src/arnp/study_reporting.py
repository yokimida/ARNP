"""Separate protocol-2 results, paired contrasts, curves and raw seed values."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
from plotly.io import to_html

from .control import atomic_json, read_json
from .study_runner import PROTOCOL


def condition(cfg):
    if cfg["model"] == "sgd":
        return f"gru{cfg['hidden_size']}"
    if cfg["model"] == "plastic":
        return "arnp_full" if cfg["recurrent_plasticity"] else "arnp_head"
    return cfg["model"]


def generate(root, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    provenance = set()
    for folder in sorted(Path(root).glob("phase1v2-final-*")):
        summary, cfg, meta = (read_json(folder / f"{name}.json") for name in ("summary", "config", "metadata"))
        if not summary or summary.get("protocol") != PROTOCOL:
            continue
        provenance.add((meta["code_sha256"], cfg["train_steps"], cfg["batch_size"],
                        cfg["support_examples"], cfg["query_examples"], cfg["rule"], cfg["target_rule"], cfg["delay"]))
        row = {"run_id": folder.name, "condition": condition(cfg), "seed": cfg["seed"],
               "parameters": meta["parameters"], "total_learned_values": meta["total_learned_values"],
               "online_rate": cfg["online_learning_rate"], "plastic_rate": cfg["plastic_lr"],
               **{k: summary[k] for k in ("adaptation_gain", "retention", "transfer", "transfer_gain",
                  "reset_loss", "reload_loss", "target_forgetting", "source_loss_after_target", "source_forgetting",
                  "experiences_to_80_three_checks", "elapsed_seconds", "peak_vram_allocated_mb")},
               **summary["timing"], **summary["connections"]}
        for phase in ("baseline", "after_support", "reset", "reload", "consolidate", "final"):
            for task, measurements in summary[phase].items():
                row.update({f"{phase}_{task}_{name}": value for name, value in measurements.items()})
        for fraction, branch in summary["consolidation_erase_branches"].items():
            for key, value in branch.items():
                row[f"erase_{fraction}_{key}"] = value
        rows.append(row)
        metrics = pd.read_csv(folder / "metrics.csv")
        metrics["condition"], metrics["seed"] = condition(cfg), cfg["seed"]
        curves.append(metrics)
    if len(provenance) > 1:
        raise ValueError("No mezclar código, datos o presupuestos diferentes")
    frame = pd.DataFrame(rows)
    if frame.empty:
        return "Todavía no hay corridas finales completas."
    frame.to_csv(output / "summary.csv", index=False)
    measures = ["adaptation_gain", "retention", "transfer", "transfer_gain", "target_forgetting",
                "source_loss_after_target", "source_forgetting", "training_seconds", "online_seconds",
                "evaluation_seconds", "io_seconds", "elapsed_seconds", "peak_rss_mb", "peak_vram_allocated_mb"]
    aggregate = frame.groupby("condition")[measures].agg(["mean", "std", "min", "max", "count"])
    aggregate.to_csv(output / "aggregate.csv")
    paired = []
    for left, right in [("arnp_full", "arnp_head"), ("arnp_head", "head_sgd"),
                        ("arnp_full", "gru34"), ("arnp_full", "gru60")]:
        a = frame[frame.condition == left].set_index("seed")
        b = frame[frame.condition == right].set_index("seed")
        for seed in a.index.intersection(b.index):
            paired.append({"contrast": f"{left} - {right}", "seed": int(seed),
                           **{k: float(a.loc[seed, k] - b.loc[seed, k]) for k in ("retention", "transfer", "target_forgetting")}})
    pd.DataFrame(paired).to_csv(output / "paired.csv", index=False)
    all_curves = pd.concat(curves, ignore_index=True)
    all_curves.to_csv(output / "curves.csv", index=False)
    figures = []
    for phase in ("pretrain", "support", "sequential"):
        subset = all_curves[all_curves.phase == phase].copy()
        subset["measurement"] = subset["experiences"] if phase != "pretrain" else subset["step"]
        fig = px.line(subset, x="measurement", y="accuracy", color="condition", line_group="seed",
                      hover_data=["seed", "split"], title=f"Mediciones reales · {phase} · cada línea es una semilla")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        figures.append(fig)
    endpoint_rows = [{"condition": r["condition"], "seed": r["seed"], "phase": phase,
                      "accuracy": r[f"{phase}_target_accuracy"]} for r in rows
                     for phase in ("baseline", "after_support", "reset", "reload", "consolidate", "final")]
    figures.append(px.line(pd.DataFrame(endpoint_rows), x="phase", y="accuracy", color="condition", line_group="seed", markers=True,
                           title="Regla nueva: adquisición, conservación y aprendizaje posterior"))
    html = '<!doctype html><meta charset="utf-8"><title>ARNP Fase 1</title><h1>Mediciones reales de tareas sintéticas</h1><p>Cinco semillas por condición. Las curvas de adaptación usan validación; los puntos de conservación usan test. Transferencia: cambio de contexto con representación fija.</p>'
    for i, fig in enumerate(figures):
        html += to_html(fig, include_plotlyjs=True if i == 0 else False, full_html=False)
    (output / "curves.html").write_text(html, encoding="utf-8")
    atomic_json(output / "verification_manifest.json", {"source": "real_synthetic", "protocol": PROTOCOL,
                "completed_final_runs": len(rows), "seeds_by_condition": frame.groupby("condition").seed.apply(list).to_dict(),
                "provenance_groups": [list(p) for p in provenance], "report_schema": 1})
    return str(output / "curves.html")
