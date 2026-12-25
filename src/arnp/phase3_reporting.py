"""Aggregation, paired statistics, scaling/transition tests and SVG reports for Phase 3."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Sequence

from .control import atomic_json

# Critical two-sided t-values for 95% confidence interval by df = n - 1.
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
}


def mean_std_ci(values: Sequence[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95": None, "min": None, "max": None}
    m = sum(clean) / n
    if n == 1:
        return {"n": 1, "mean": m, "std": 0.0, "ci95": None, "min": m, "max": m}
    var = sum((x - m) ** 2 for x in clean) / (n - 1)
    sd = math.sqrt(var)
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    ci95 = t_crit * sd / math.sqrt(n)
    return {"n": n, "mean": m, "std": sd, "ci95": ci95, "min": min(clean), "max": max(clean)}


def _ranks(vals: Sequence[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return num / (dx * dy)


def fit_power_law_decay(widths: Sequence[int], values: Sequence[float]) -> dict[str, float | None]:
    """Fit y ~ c * H^(-beta) via OLS in log-log space. Positive beta => decay with H."""
    pairs = [(float(w), float(v)) for w, v in zip(widths, values) if v is not None and v > 0]
    if len(pairs) < 3:
        return {"beta": None, "r2": None, "intercept": None, "ratio_1024_to_64": None}
    lx = [math.log(w) for w, _ in pairs]
    ly = [math.log(v) for _, v in pairs]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    sxx = sum((x - mx) ** 2 for x in lx)
    sxy = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    slope = sxy / max(sxx, 1e-12)
    intercept = my - slope * mx
    preds = [intercept + slope * x for x in lx]
    ss_res = sum((y - p) ** 2 for y, p in zip(ly, preds))
    ss_tot = sum((y - my) ** 2 for y in ly)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12) if ss_tot > 1e-12 else 0.0
    by_w = {int(w): v for w, v in pairs}
    ratio = (by_w[1024] / by_w[64]) if (64 in by_w and 1024 in by_w and by_w[64] > 0) else None
    return {"beta": -slope, "r2": r2, "intercept": intercept, "ratio_1024_to_64": ratio}


def transition_vs_linear_test(
    points: Sequence[tuple[int, float]],
    widths_ordered: Sequence[int] = (64, 128, 256, 512, 1024),
) -> dict[str, Any]:
    """Compare smooth linear-in-log2(H) scaling vs 4-param logistic step via AIC/BIC,
    and compute max single-doubling share of total gain (preregistered H3c criterion).
    """
    valid = [(math.log2(float(w)), float(y)) for w, y in points if y is not None and math.isfinite(float(y))]
    n = len(valid)
    if n < 5:
        return {"n": n, "insufficient_data": True}

    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in valid) / max(sxx, 1e-12)
    intercept = my - slope * mx
    rss_lin = sum((y - (intercept + slope * x)) ** 2 for x, y in valid)

    # Deterministic 2D grid + local refinement for logistic: y = c0 + c1 / (1 + exp(-k*(x - x0))).
    # For fixed (k, x0), c0 and c1 have exact closed-form 2x2 OLS solution!
    def _best_c0_c1(k_val: float, x0_val: float) -> tuple[float, float, float]:
        ss = [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, k_val * (x - x0_val))))) for x in xs]
        ms = sum(ss) / n
        den = sum((s - ms) ** 2 for s in ss)
        if den <= 1e-12:
            c1 = 0.0
            c0 = my
        else:
            c1 = sum((s - ms) * (y - my) for s, y in zip(ss, ys)) / den
            c0 = my - c1 * ms
        rss = sum((y - (c0 + c1 * s)) ** 2 for s, y in zip(ss, ys))
        return rss, c0, c1

    best_log = (float("inf"), 1.0, 8.0, my, 0.0)
    for k_idx in range(1, 31):
        k_val = 0.4 * k_idx  # 0.4 .. 12.0
        for x0_idx in range(55, 106):
            x0_val = 0.1 * x0_idx  # 5.5 .. 10.5 (covers log2(64)=6 .. log2(1024)=10)
            rss, c0, c1 = _best_c0_c1(k_val, x0_val)
            if rss < best_log[0]:
                best_log = (rss, k_val, x0_val, c0, c1)
    rss_log, best_k, best_x0, best_c0, best_c1 = best_log

    # Gaussian AIC / BIC (with variance parameter counted: k_lin=3, k_log=5, or standard 2 vs 4).
    eps = 1e-12
    aic_lin = n * math.log(max(rss_lin / n, eps)) + 2 * 2
    bic_lin = n * math.log(max(rss_lin / n, eps)) + 2 * math.log(n)
    aic_log = n * math.log(max(rss_log / n, eps)) + 2 * 4
    bic_log = n * math.log(max(rss_log / n, eps)) + 4 * math.log(n)

    by_w: dict[int, list[float]] = {w: [] for w in widths_ordered}
    for w, y in points:
        if w in by_w and y is not None:
            by_w[w].append(float(y))
    means = {w: (sum(vs) / len(vs)) for w, vs in by_w.items() if vs}
    doublings = []
    for i in range(len(widths_ordered) - 1):
        w1, w2 = widths_ordered[i], widths_ordered[i + 1]
        if w1 in means and w2 in means:
            doublings.append((f"{w1}->{w2}", means[w2] - means[w1]))
    total_gain = means.get(widths_ordered[-1], 0.0) - means.get(widths_ordered[0], 0.0)
    max_step_label, max_step_gain = max(doublings, key=lambda t: t[1]) if doublings else ("none", 0.0)
    max_step_share = (max_step_gain / total_gain) if total_gain > 1e-6 else 0.0

    sharp_transition = bool(
        total_gain >= 0.20
        and max_step_gain >= 0.20
        and max_step_share >= 0.60
        and aic_log < aic_lin
        and bic_log < bic_lin
    )
    return {
        "n": n,
        "linear_slope_per_doubling": slope,
        "rss_linear": rss_lin,
        "rss_logistic": rss_log,
        "aic_linear": aic_lin,
        "aic_logistic": aic_log,
        "bic_linear": bic_lin,
        "bic_logistic": bic_log,
        "logistic_better_aic": aic_log < aic_lin,
        "logistic_better_bic": bic_log < bic_lin,
        "logistic_k": best_k,
        "logistic_midpoint_log2_h": best_x0,
        "logistic_midpoint_h": 2.0 ** best_x0,
        "logistic_c0": best_c0,
        "logistic_c1": best_c1,
        "total_gain_64_to_1024": total_gain,
        "max_doubling_step": max_step_label,
        "max_doubling_gain": max_step_gain,
        "max_doubling_share": max_step_share,
        "sharp_transition_confirmed": sharp_transition,
    }


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(
    rows: Sequence[dict[str, Any]],
    metric_keys: Sequence[str],
    group_keys: Sequence[str] = ("hidden_size", "condition"),
) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for key, items in sorted(groups.items()):
        rec: dict[str, Any] = {k: v for k, v in zip(group_keys, key)}
        rec["n_seeds"] = len(items)
        for mk in metric_keys:
            stats = mean_std_ci([it.get(mk) for it in items])
            rec[f"{mk}_mean"] = stats["mean"]
            rec[f"{mk}_std"] = stats["std"]
            rec[f"{mk}_ci95"] = stats["ci95"]
        out.append(rec)
    return out


def paired_contrasts(
    rows: Sequence[dict[str, Any]],
    pairs: Sequence[tuple[str, str]],
    metric_keys: Sequence[str],
    widths: Sequence[int],
) -> list[dict[str, Any]]:
    idx = {(int(r["hidden_size"]), str(r["condition"]), int(r["seed"])): r for r in rows}
    seeds_by_w = {w: sorted({int(r["seed"]) for r in rows if int(r["hidden_size"]) == w}) for w in widths}
    out: list[dict[str, Any]] = []
    for w in widths:
        for cond_a, cond_b in pairs:
            rec: dict[str, Any] = {"hidden_size": w, "contrast": f"{cond_a} - {cond_b}"}
            matched_seeds = [s for s in seeds_by_w[w] if (w, cond_a, s) in idx and (w, cond_b, s) in idx]
            if not matched_seeds:
                continue
            rec["n_seeds"] = len(matched_seeds)
            for mk in metric_keys:
                diffs = []
                for s in matched_seeds:
                    va, vb = idx[(w, cond_a, s)].get(mk), idx[(w, cond_b, s)].get(mk)
                    if va is not None and vb is not None:
                        diffs.append(float(va) - float(vb))
                st = mean_std_ci(diffs)
                rec[f"{mk}_diff_mean"] = st["mean"]
                rec[f"{mk}_diff_std"] = st["std"]
                rec[f"{mk}_diff_ci95"] = st["ci95"]
            out.append(rec)
    return out


def paired_width_gain(
    rows: Sequence[dict[str, Any]],
    condition: str,
    metric_key: str,
    w_low: int = 64,
    w_high: int = 1024,
) -> dict[str, Any]:
    idx = {(int(r["hidden_size"]), str(r["condition"]), int(r["seed"])): r for r in rows}
    seeds = sorted({int(r["seed"]) for r in rows if str(r["condition"]) == condition})
    diffs = []
    for s in seeds:
        if (w_low, condition, s) in idx and (w_high, condition, s) in idx:
            vl, vh = idx[(w_low, condition, s)].get(metric_key), idx[(w_high, condition, s)].get(metric_key)
            if vl is not None and vh is not None:
                diffs.append(float(vh) - float(vl))
    st = mean_std_ci(diffs)
    return {"condition": condition, "metric": metric_key, "from_h": w_low, "to_h": w_high, **st}


def write_scaling_html(
    path: Path,
    title: str,
    agg_rows: Sequence[dict[str, Any]],
    metric_key: str,
    y_label: str,
    conditions_order: Sequence[str],
    widths: Sequence[int],
) -> None:
    """Self-contained SVG line chart (zero CDN dependencies) of metric vs log2(H)."""
    palette = {
        "arnp_rec_owm_nodale": "#16a34a",
        "arnp_full_owm_nodale": "#16a34a",
        "arnp_rec_owm_dale": "#2563eb",
        "arnp_full_owm_dale": "#2563eb",
        "arnp_no_owm": "#f59e0b",
        "arnp_full_no_owm": "#f59e0b",
        "head_sgd_owm": "#64748b",
        "gru_sgd": "#dc2626",
        "gru_replay": "#9333ea",
    }
    lookup = {(int(r["hidden_size"]), str(r["condition"])): r for r in agg_rows}
    w_svg, h_svg = 860, 440
    pad_l, pad_r, pad_t, pad_b = 70, 220, 45, 55
    plot_w = w_svg - pad_l - pad_r
    plot_h = h_svg - pad_t - pad_b
    log_ws = [math.log2(w) for w in widths]
    x_min, x_max = min(log_ws), max(log_ws)

    def sx(w: int) -> float:
        return pad_l + (math.log2(w) - x_min) / max(x_max - x_min, 1e-6) * plot_w

    def sy(y: float) -> float:
        y_clamped = max(0.40, min(1.02, y))
        return pad_t + (1.02 - y_clamped) / (1.02 - 0.40) * plot_h

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_svg}" height="{h_svg}" '
        f'style="background:#ffffff;font-family:Segoe UI,Arial,sans-serif">',
        f'<text x="{pad_l}" y="26" font-size="16" font-weight="bold" fill="#0f172a">{title}</text>',
    ]
    for y_tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        yy = sy(y_tick)
        svg_lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        svg_lines.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{int(y_tick * 100)}%</text>')
    for w in widths:
        xx = sx(w)
        svg_lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" stroke="#f1f5f9"/>')
        svg_lines.append(f'<text x="{xx:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" font-size="11" fill="#475569">{w}</text>')
    svg_lines.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{h_svg - 12}" text-anchor="middle" font-size="12" fill="#334155">Hidden size H (log2 scale)</text>')
    svg_lines.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})" text-anchor="middle" font-size="12" fill="#334155">{y_label}</text>')

    legend_y = pad_t + 16
    for cond in conditions_order:
        color = palette.get(cond, "#334155")
        pts = []
        for w in widths:
            rec = lookup.get((w, cond))
            if rec and rec.get(f"{metric_key}_mean") is not None:
                val = float(rec[f"{metric_key}_mean"])
                sd = float(rec.get(f"{metric_key}_std") or 0.0)
                pts.append((w, val, sd))
        if not pts:
            continue
        path_d = " ".join(("M" if i == 0 else "L") + f"{sx(w):.1f},{sy(v):.1f}" for i, (w, v, _) in enumerate(pts))
        svg_lines.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for w, v, sd in pts:
            xx, yy = sx(w), sy(v)
            if sd > 0:
                svg_lines.append(f'<line x1="{xx:.1f}" y1="{sy(v - sd):.1f}" x2="{xx:.1f}" y2="{sy(v + sd):.1f}" stroke="{color}" stroke-width="1.2" opacity="0.6"/>')
            svg_lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="{color}"/>')
        lx = pad_l + plot_w + 18
        svg_lines.append(f'<line x1="{lx}" y1="{legend_y}" x2="{lx + 20}" y2="{legend_y}" stroke="{color}" stroke-width="2.6"/>')
        svg_lines.append(f'<text x="{lx + 26}" y="{legend_y + 4}" font-size="12" fill="#0f172a">{cond}</text>')
        legend_y += 22

    svg_lines.append("</svg>")
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title></head><body style='margin:24px;background:#f8fafc'>"
        + "\n".join(svg_lines)
        + "</body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def save_battery_report(
    out_dir: Path,
    *,
    title: str,
    rows: list[dict[str, Any]],
    metric_keys: Sequence[str],
    contrast_pairs: Sequence[tuple[str, str]],
    primary_metric: str,
    primary_label: str,
    conditions_order: Sequence[str],
    widths: Sequence[int],
    extra_stats: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "summary.csv", rows)
    agg = aggregate_rows(rows, metric_keys)
    write_csv(out_dir / "aggregate.csv", agg)
    paired = paired_contrasts(rows, contrast_pairs, metric_keys, widths)
    write_csv(out_dir / "paired.csv", paired)
    write_scaling_html(
        out_dir / "scaling.html", title, agg, primary_metric, primary_label, conditions_order, widths
    )
    atomic_json(out_dir / "scaling_stats.json", extra_stats)
    atomic_json(out_dir / "manifest.json", manifest)
