"""Aggregation, paired contrasts, horizon/width scaling statistics and SVG plots for Phase 4."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from .control import atomic_json
from .phase3_reporting import aggregate_rows, mean_std_ci, write_csv


def paired_contrasts_by_hl(
    rows: Sequence[dict[str, Any]],
    pairs: Sequence[tuple[str, str]],
    metric_keys: Sequence[str],
) -> list[dict[str, Any]]:
    idx = {(int(r["hidden_size"]), int(r["delay"]), str(r["condition"]), int(r["seed"])): r for r in rows}
    hl_keys = sorted({(int(r["hidden_size"]), int(r["delay"])) for r in rows})
    out: list[dict[str, Any]] = []
    for h, delay in hl_keys:
        seeds = sorted({int(r["seed"]) for r in rows if int(r["hidden_size"]) == h and int(r["delay"]) == delay})
        for cond_a, cond_b in pairs:
            matched = [s for s in seeds if (h, delay, cond_a, s) in idx and (h, delay, cond_b, s) in idx]
            if not matched:
                continue
            rec: dict[str, Any] = {
                "hidden_size": h, "delay": delay,
                "contrast": f"{cond_a} - {cond_b}", "n_seeds": len(matched),
            }
            for mk in metric_keys:
                diffs = []
                for s in matched:
                    va, vb = idx[(h, delay, cond_a, s)].get(mk), idx[(h, delay, cond_b, s)].get(mk)
                    if va is not None and vb is not None:
                        diffs.append(float(va) - float(vb))
                st = mean_std_ci(diffs)
                rec[f"{mk}_diff_mean"] = st["mean"]
                rec[f"{mk}_diff_std"] = st["std"]
                rec[f"{mk}_diff_ci95"] = st["ci95"]
            out.append(rec)
    return out


def paired_horizon_delta(
    rows: Sequence[dict[str, Any]],
    condition: str,
    hidden_size: int,
    metric_key: str,
    l_low: int = 1,
    l_high: int = 3,
) -> dict[str, Any]:
    idx = {(int(r["hidden_size"]), int(r["delay"]), str(r["condition"]), int(r["seed"])): r for r in rows}
    seeds = sorted({
        int(r["seed"]) for r in rows
        if int(r["hidden_size"]) == hidden_size and str(r["condition"]) == condition
    })
    diffs = []
    for s in seeds:
        if (hidden_size, l_low, condition, s) in idx and (hidden_size, l_high, condition, s) in idx:
            vl = idx[(hidden_size, l_low, condition, s)].get(metric_key)
            vh = idx[(hidden_size, l_high, condition, s)].get(metric_key)
            if vl is not None and vh is not None:
                diffs.append(float(vh) - float(vl))
    st = mean_std_ci(diffs)
    return {
        "condition": condition, "hidden_size": hidden_size,
        "metric": metric_key, "from_l": l_low, "to_l": l_high, **st,
    }


def paired_width_delta_at_delay(
    rows: Sequence[dict[str, Any]],
    condition: str,
    delay: int,
    metric_key: str,
    h_low: int = 64,
    h_high: int = 1024,
) -> dict[str, Any]:
    idx = {(int(r["hidden_size"]), int(r["delay"]), str(r["condition"]), int(r["seed"])): r for r in rows}
    seeds = sorted({
        int(r["seed"]) for r in rows
        if int(r["delay"]) == delay and str(r["condition"]) == condition
    })
    diffs = []
    for s in seeds:
        if (h_low, delay, condition, s) in idx and (h_high, delay, condition, s) in idx:
            vl = idx[(h_low, delay, condition, s)].get(metric_key)
            vh = idx[(h_high, delay, condition, s)].get(metric_key)
            if vl is not None and vh is not None:
                diffs.append(float(vh) - float(vl))
    st = mean_std_ci(diffs)
    return {
        "condition": condition, "delay": delay,
        "metric": metric_key, "from_h": h_low, "to_h": h_high, **st,
    }


_PALETTE = {
    "arnp_dg_1step_owm": "#16a34a",
    "arnp_dg_eprop_in_owm": "#0ea5e9",
    "arnp_dg_no_owm": "#f59e0b",
    "arnp_ungated_owm": "#94a3b8",
    "head_sgd_owm_dg": "#64748b",
    "gru_sgd": "#dc2626",
    "gru_replay": "#9333ea",
}


def write_battery_4_1_html(
    path: Path,
    title: str,
    agg_rows: Sequence[dict[str, Any]],
    conditions_order: Sequence[str],
    delays: Sequence[int] = (1, 2),
) -> None:
    """Self-contained zero-CDN SVG bar comparison for Battery 4.1 (L=1 and L=2, H=256)."""
    lookup = {(int(r["delay"]), str(r["condition"])): r for r in agg_rows}
    panel_w, panel_h = 460, 340
    total_w = 24 + len(delays) * panel_w
    total_h = panel_h + 70
    pad_l, pad_r, pad_t, pad_b = 58, 18, 46, 108
    plot_w = panel_w - pad_l - pad_r
    plot_h = panel_h - pad_t - pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" '
        f'style="background:#ffffff;font-family:Segoe UI,Arial,sans-serif">',
        f'<text x="24" y="26" font-size="16" font-weight="bold" fill="#0f172a">{title}</text>',
    ]
    for p_idx, delay in enumerate(delays):
        ox = 12 + p_idx * panel_w
        oy = 36

        def sy(v: float) -> float:
            vc = max(0.40, min(1.02, v))
            return oy + pad_t + (1.02 - vc) / (1.02 - 0.40) * plot_h

        lines.append(f'<text x="{ox + pad_l}" y="{oy + 24}" font-size="13" font-weight="bold" fill="#1e293b">L = {delay} distractor{"es" if delay > 1 else ""} (H = 256)</text>')
        for yt in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            yy = sy(yt)
            lines.append(f'<line x1="{ox + pad_l}" y1="{yy:.1f}" x2="{ox + pad_l + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{ox + pad_l - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{int(yt * 100)}%</text>')

        n_c = len(conditions_order)
        slot_w = plot_w / max(n_c, 1)
        bar_w = min(32.0, slot_w * 0.56)
        base_y = sy(0.40)
        for c_idx, cond in enumerate(conditions_order):
            rec = lookup.get((delay, cond))
            if not rec or rec.get("cl_mean_accuracy_mean") is None:
                continue
            val = float(rec["cl_mean_accuracy_mean"])
            sd = float(rec.get("cl_mean_accuracy_std") or 0.0)
            cx = ox + pad_l + (c_idx + 0.5) * slot_w
            top_y = sy(val)
            color = _PALETTE.get(cond, "#334155")
            lines.append(
                f'<rect x="{cx - bar_w / 2:.1f}" y="{top_y:.1f}" width="{bar_w:.1f}" '
                f'height="{max(1.0, base_y - top_y):.1f}" fill="{color}" rx="3" opacity="0.88"/>'
            )
            if sd > 0:
                lines.append(
                    f'<line x1="{cx:.1f}" y1="{sy(val - sd):.1f}" x2="{cx:.1f}" y2="{sy(val + sd):.1f}" '
                    f'stroke="#0f172a" stroke-width="1.3"/>'
                )
            lines.append(
                f'<text x="{cx:.1f}" y="{top_y - 6:.1f}" text-anchor="middle" font-size="10" '
                f'font-weight="bold" fill="#0f172a">{val * 100:.1f}%</text>'
            )
            lines.append(
                f'<text x="{cx:.1f}" y="{base_y + 12:.1f}" text-anchor="end" font-size="10" '
                f'fill="#334155" transform="rotate(-38 {cx:.1f} {base_y + 12:.1f})">{cond}</text>'
            )
    lines.append("</svg>")
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title></head><body style='margin:24px;background:#f8fafc'>"
        + "\n".join(lines)
        + "</body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def write_battery_4_2b_html(
    path: Path,
    title: str,
    agg_rows: Sequence[dict[str, Any]],
    conditions_order: Sequence[str],
    widths: Sequence[int] = (64, 256, 1024),
    delays: Sequence[int] = (1, 2, 3),
) -> None:
    """Self-contained zero-CDN 3-panel SVG (L=1, 2, 3) of CL_4 vs log2(H)."""
    lookup = {(int(r["hidden_size"]), int(r["delay"]), str(r["condition"])): r for r in agg_rows}
    panel_w, panel_h = 310, 320
    legend_w = 190
    total_w = 24 + len(delays) * panel_w + legend_w
    total_h = panel_h + 60
    pad_l, pad_r, pad_t, pad_b = 50, 18, 42, 48
    plot_w = panel_w - pad_l - pad_r
    plot_h = panel_h - pad_t - pad_b
    log_ws = [math.log2(w) for w in widths]
    x_min, x_max = min(log_ws), max(log_ws)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" '
        f'style="background:#ffffff;font-family:Segoe UI,Arial,sans-serif">',
        f'<text x="20" y="26" font-size="16" font-weight="bold" fill="#0f172a">{title}</text>',
    ]
    for p_idx, delay in enumerate(delays):
        ox = 12 + p_idx * panel_w
        oy = 36

        def sx(w: int) -> float:
            return ox + pad_l + (math.log2(w) - x_min) / max(x_max - x_min, 1e-6) * plot_w

        def sy(v: float) -> float:
            vc = max(0.40, min(1.02, v))
            return oy + pad_t + (1.02 - vc) / (1.02 - 0.40) * plot_h

        lines.append(f'<text x="{ox + pad_l}" y="{oy + 22}" font-size="13" font-weight="bold" fill="#1e293b">L = {delay} distractor{"es" if delay > 1 else ""}</text>')
        for yt in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            yy = sy(yt)
            lines.append(f'<line x1="{ox + pad_l}" y1="{yy:.1f}" x2="{ox + pad_l + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{ox + pad_l - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{int(yt * 100)}%</text>')
        for w in widths:
            xx = sx(w)
            lines.append(f'<line x1="{xx:.1f}" y1="{oy + pad_t}" x2="{xx:.1f}" y2="{oy + pad_t + plot_h}" stroke="#f1f5f9"/>')
            lines.append(f'<text x="{xx:.1f}" y="{oy + pad_t + plot_h + 18}" text-anchor="middle" font-size="11" fill="#475569">{w}</text>')
        lines.append(f'<text x="{ox + pad_l + plot_w / 2:.1f}" y="{oy + pad_t + plot_h + 36}" text-anchor="middle" font-size="11" fill="#334155">H (log2)</text>')

        for cond in conditions_order:
            color = _PALETTE.get(cond, "#334155")
            pts = []
            for w in widths:
                rec = lookup.get((w, delay, cond))
                if rec and rec.get("cl_mean_accuracy_mean") is not None:
                    pts.append((w, float(rec["cl_mean_accuracy_mean"]), float(rec.get("cl_mean_accuracy_std") or 0.0)))
            if not pts:
                continue
            path_d = " ".join(("M" if i == 0 else "L") + f"{sx(w):.1f},{sy(v):.1f}" for i, (w, v, _) in enumerate(pts))
            lines.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.4"/>')
            for w, v, sd in pts:
                xx, yy = sx(w), sy(v)
                if sd > 0:
                    lines.append(f'<line x1="{xx:.1f}" y1="{sy(v - sd):.1f}" x2="{xx:.1f}" y2="{sy(v + sd):.1f}" stroke="{color}" stroke-width="1.2" opacity="0.6"/>')
                lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="{color}"/>')

    lx = 18 + len(delays) * panel_w
    ly = 90
    for cond in conditions_order:
        color = _PALETTE.get(cond, "#334155")
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{color}" stroke-width="2.6"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly + 4}" font-size="12" fill="#0f172a">{cond}</text>')
        ly += 24

    lines.append("</svg>")
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title></head><body style='margin:24px;background:#f8fafc'>"
        + "\n".join(lines)
        + "</body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def save_phase4_battery_report(
    out_dir: Path,
    *,
    battery: str,
    title: str,
    rows: list[dict[str, Any]],
    metric_keys: Sequence[str],
    contrast_pairs: Sequence[tuple[str, str]],
    conditions_order: Sequence[str],
    extra_stats: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "summary.csv", rows)
    agg = aggregate_rows(rows, metric_keys, group_keys=("hidden_size", "delay", "condition"))
    # Attach exact trainable parameter count to every aggregate row.
    param_map = {(int(r["hidden_size"]), str(r["condition"])): int(r["trainable_parameters"]) for r in rows}
    gru_map = {int(r["hidden_size"]): int(r["trainable_parameters"]) for r in rows if str(r["condition"]) == "gru_sgd"}
    for rec in agg:
        h = int(rec["hidden_size"])
        c = str(rec["condition"])
        p = param_map.get((h, c))
        rec["trainable_parameters"] = p
        rec["param_ratio_vs_gru"] = (p / gru_map[h]) if (p is not None and h in gru_map and gru_map[h] > 0) else None
    write_csv(out_dir / "aggregate.csv", agg)
    paired = paired_contrasts_by_hl(rows, contrast_pairs, metric_keys)
    write_csv(out_dir / "paired.csv", paired)
    if battery == "4.1":
        write_battery_4_1_html(out_dir / "comparison.html", title, agg, conditions_order, delays=(1, 2))
    else:
        write_battery_4_2b_html(out_dir / "scaling_horizon.html", title, agg, conditions_order, widths=(64, 256, 1024), delays=(1, 2, 3))
    atomic_json(out_dir / "stats.json", extra_stats)
    atomic_json(out_dir / "manifest.json", manifest)
