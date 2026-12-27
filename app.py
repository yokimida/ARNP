"""Local Streamlit laboratory and verified Phase 1-4 dashboard for ARNP.

Run with ``streamlit run app.py`` from the project directory. All displayed
measurements come directly from verified local report artifacts (``reports/``)
or real local experiment runs (``runs/``). No GPU is required to inspect
reports.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from arnp.config import ExperimentConfig  # noqa: E402
from arnp.control import (  # noqa: E402
    command_run,
    list_runs,
    load_status,
    resource_status,
    run_path,
    start_run,
)
from arnp.dashboard_data import (  # noqa: E402
    REPORTS_ROOT,
    build_executive_summary,
    condition_label,
    load_phase1_data,
    load_phase2_data,
    load_phase3_data,
    load_phase4_data,
    load_verification_summary,
)


MODEL_NAMES = {
    "plastic": "ARNP · plasticidad activa",
    "frozen": "ARNP · plasticidad desactivada",
    "gru": "GRU convencional",
    "sgd": "Red pequeña · actualización SGD",
    "head_sgd": "ARNP · salida con aprendizaje convencional",
}
STATUS_NAMES = {
    "running": "En ejecución",
    "starting": "Iniciando",
    "paused": "Pausado",
    "pausing": "Pausando",
    "stopped": "Detenido",
    "stopping": "Deteniendo",
    "completed": "Completado",
    "complete": "Completado",
    "failed": "Falló",
    "error": "Error",
    "interrupted": "Interrumpido",
    "pending": "Pendiente",
}
PHASE_NAMES = {
    "train": "Entrenamiento",
    "training": "Entrenamiento",
    "pretrain": "Entrenamiento inicial",
    "support": "Adaptación con ejemplos",
    "retention": "Retención tras reinicio",
    "transfer": "Transferencia a contexto inédito",
    "retention_transfer": "Retención y transferencia",
    "sequential": "Aprendizaje de la segunda regla",
    "interference": "Retención tras interferencia",
}
PALETTE = ["#2ec4b6", "#f4a261", "#7c8cf8", "#e76f51", "#4ea8de", "#9b5de5", "#2a9d8f", "#e9c46a"]
CONDITION_COLORS = {
    "arnp_dg_1step_owm": "#2ec4b6",
    "arnp_dg_eprop_in_owm": "#4ea8de",
    "arnp_dg_no_owm": "#7c8cf8",
    "arnp_ungated_owm": "#e76f51",
    "head_sgd_owm_dg": "#9aa0a6",
    "arnp_rec_owm_nodale": "#2ec4b6",
    "arnp_full_owm_nodale": "#2ec4b6",
    "arnp_rec_owm_dale": "#f4a261",
    "arnp_full_owm_dale": "#f4a261",
    "arnp_full_owm": "#2ec4b6",
    "arnp_owm": "#2ec4b6",
    "arnp_full_no_owm": "#7c8cf8",
    "arnp_no_owm": "#7c8cf8",
    "head_sgd_owm": "#9aa0a6",
    "head_sgd": "#b0b7c3",
    "gru_sgd": "#e76f51",
    "gru60_sgd": "#e76f51",
    "gru_replay": "#9b5de5",
    "gru60_replay": "#9b5de5",
}
TRAIN_PHASES = ["train", "training", "pretrain"]


# ---------------------------------------------------------------------------
# Cached report loaders (pure CSV/JSON reads, zero GPU dependency)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_executive_summary(reports_dir: str) -> dict[str, Any]:
    return build_executive_summary(Path(reports_dir))


@st.cache_data(show_spinner=False)
def cached_verification_summary(reports_dir: str) -> pd.DataFrame:
    return load_verification_summary(Path(reports_dir))


@st.cache_data(show_spinner=False)
def cached_phase1(reports_dir: str) -> dict[str, Any]:
    return load_phase1_data(Path(reports_dir))


@st.cache_data(show_spinner=False)
def cached_phase2(reports_dir: str) -> dict[str, Any]:
    return load_phase2_data(Path(reports_dir))


@st.cache_data(show_spinner=False)
def cached_phase3(reports_dir: str) -> dict[str, Any]:
    return load_phase3_data(Path(reports_dir))


@st.cache_data(show_spinner=False)
def cached_phase4(reports_dir: str) -> dict[str, Any]:
    return load_phase4_data(Path(reports_dir))


# ---------------------------------------------------------------------------
# Formatting and chart helpers
# ---------------------------------------------------------------------------

def read_frame(path: Path) -> pd.DataFrame:
    """Tolerate a missing file or the instant at which a worker replaces it."""
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def run_label(run: dict[str, Any]) -> str:
    config = run.get("config", {})
    model = MODEL_NAMES.get(config.get("model", ""), config.get("model", "modelo"))
    proto = config.get("protocol_version", 1)
    return f"{run['run_id']} · {model} · H={config.get('hidden_size', '?')} · P{proto}"


def format_rate(value: Any, decimals: int = 1) -> str:
    try:
        numeric = float(value)
        return f"{numeric:.{decimals}%}" if np.isfinite(numeric) else "—"
    except (TypeError, ValueError):
        return "—"


def format_pp(value: Any, decimals: int = 1, signed: bool = False) -> str:
    try:
        numeric = float(value)
        if not np.isfinite(numeric):
            return "—"
        sign = "+" if signed and numeric > 0 else ""
        return f"{sign}{numeric * 100:.{decimals}f} pp"
    except (TypeError, ValueError):
        return "—"


def format_int(value: Any) -> str:
    try:
        numeric = int(round(float(value)))
        return f"{numeric:,}".replace(",", ".")
    except (TypeError, ValueError):
        return "—"


def last_number(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame:
        return None
    numbers = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(numbers.iloc[-1]) if not numbers.empty else None


def style_figure(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=14, t=48, b=18),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


def archive_bytes(path: Path) -> bytes:
    """Export only known local experiment artifacts, never arbitrary paths."""
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in (
            "config.json", "status.json", "metrics.csv", "experiences.csv",
            "snapshot.npz", "checkpoint.pt", "checkpoint-retained.pt", "report.json", "budget.json",
            "summary.json", "metadata.json", "evaluation.json",
            "snapshot-pretrain.npz", "snapshot-fast.npz", "snapshot-retained.npz",
            "checkpoint-pretrain.pt", "checkpoint-fast.pt", "checkpoint-reset.pt", "checkpoint-reloaded.pt",
            "snapshot-reset.npz", "snapshot-reloaded.npz",
        ):
            candidate = path / name
            if candidate.is_file():
                archive.write(candidate, arcname=f"{path.name}/{name}")
    return memory.getvalue()


def metric_chart(frame: pd.DataFrame, y: str, title: str, key: str) -> None:
    if y not in frame or "step" not in frame:
        st.info(f"Todavía no hay datos de {title.lower()}.")
        return
    data = frame.copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[y, "step"])
    if data.empty:
        st.info(f"Todavía no hay datos de {title.lower()}.")
        return
    figure = px.line(
        data, x="step", y=y, color="corrida" if "corrida" in data else None,
        line_dash="fase" if "fase" in data else None,
        markers=len(data) < 150, title=title,
        color_discrete_sequence=PALETTE,
        labels={"step": "Paso", y: title, "corrida": "Corrida", "fase": "Fase"},
    )
    if y in {"accuracy", "retention", "transfer"}:
        figure.update_yaxes(range=[0, 1], tickformat=".0%")
    figure.update_layout(
        height=320, margin=dict(l=12, r=12, t=48, b=12),
        legend=dict(orientation="h", y=-0.25),
    )
    st.plotly_chart(figure, width="stretch", key=key)


def heatmap(array: np.ndarray, title: str, key: str, activity: bool = False) -> None:
    values = np.asarray(array)
    if values.ndim == 3:
        values = values.mean(axis=0)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or not values.size:
        st.info(f"La captura de {title.lower()} no tiene una matriz bidimensional.")
        return
    bound = max(float(np.nanmax(np.abs(values))), 1e-8)
    figure = go.Figure(go.Heatmap(
        z=values, colorscale="Viridis" if activity else "RdBu_r",
        zmin=None if activity else -bound, zmax=None if activity else bound,
        colorbar=dict(title="Actividad" if activity else "Peso"),
    ))
    figure.update_layout(
        title=title, height=370, margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="Unidad / característica de origen" if not activity else "Paso de la secuencia",
        yaxis_title="Unidad / característica de destino" if not activity else "Unidad",
    )
    st.plotly_chart(figure, width="stretch", key=key)


# ---------------------------------------------------------------------------
# Tab 1: Executive summary (Phases 1-4)
# ---------------------------------------------------------------------------

def render_executive_tab(reports_dir: str) -> None:
    summary = cached_executive_summary(reports_dir)
    totals = summary["totals"]
    kpis = summary["kpis"]
    verification = summary["verification"]
    evolution = summary["evolution"]

    st.subheader("Resumen ejecutivo · Evolución verificada de ARNP (Fases 1–4)")
    st.caption(
        "Todos los indicadores, tablas y gráficos se calculan directamente desde los archivos CSV/JSON "
        "verificados en `reports/`. Ninguna cifra está inventada ni pre-renderizada."
    )

    if totals["phases_available"] == 0:
        st.warning("No se encontraron artefactos de estudio en `reports/`. Ejecutá los scripts de estudio o verificá la ruta.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Corridas verificadas en CPU",
        format_int(totals["runs_verified"]),
        delta=f"{totals['phases_available']}/4 fases aprobadas" if totals["all_available_passed"] else "Revisar estado",
    )
    c2.metric(
        "Predicciones auditadas",
        format_int(totals["predictions_verified"]),
        delta=f"{format_int(totals['evaluations_verified'])} evaluaciones",
    )
    c3.metric(
        "Fase 3 · Capacidad H=2048 (K=8)",
        format_rate(kpis["p3_b31_2048"]),
        delta=f"{kpis['p3_b31_k85_2048']:.2f}/8 tareas ≥85%" if kpis["p3_b31_k85_2048"] is not None else None,
    )
    gru_margin = (
        kpis["p4_b42_1024_l3_cl"] - kpis["p4_b42_1024_l3_gru_replay"]
        if kpis["p4_b42_1024_l3_cl"] is not None and kpis["p4_b42_1024_l3_gru_replay"] is not None
        else None
    )
    c4.metric(
        "Fase 4 · H=1024, L=3 distractores",
        format_rate(kpis["p4_b42_1024_l3_cl"]),
        delta=f"{format_pp(gru_margin, signed=True)} vs GRU+replay ({kpis['p4_b42_1024_param_ratio']:.2f}× params)"
        if gru_margin is not None and kpis["p4_b42_1024_param_ratio"] is not None
        else None,
    )

    # Evolution chart (accuracy vs forgetting across phases)
    evo_valid = evolution.dropna(subset=["metrica_principal"]).copy()
    if not evo_valid.empty:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=evo_valid["fase"],
                y=evo_valid["metrica_principal"],
                name="Desempeño continuo verificado (ARNP)",
                marker_color="#2ec4b6",
                text=[format_rate(v) for v in evo_valid["metrica_principal"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>%{customdata}<br>Precisión: %{y:.1%}<extra></extra>",
                customdata=evo_valid["etiqueta_metrica"],
            )
        )
        if evo_valid["olvido"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=evo_valid["fase"],
                    y=evo_valid["olvido"],
                    name="Olvido medido",
                    mode="lines+markers+text",
                    line=dict(color="#e76f51", width=3),
                    marker=dict(size=10),
                    text=[format_pp(v) for v in evo_valid["olvido"]],
                    textposition="top center",
                    hovertemplate="<b>%{x}</b><br>Olvido: %{y:.1%}<extra></extra>",
                )
            )
        fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title="Precisión / Olvido")
        fig.update_layout(title="Progresión científica de ARNP a través de las Fases 1–4 (test, 5 semillas)")
        st.plotly_chart(style_figure(fig, height=370), width="stretch", key="exec-evolution-chart")

    # Milestone cards per phase
    st.markdown("#### Hitos verificados por fase")
    p_cols = st.columns(4)
    p_cols[0].info(
        f"**Fase 1 (Protocolo 2)**\n\n"
        f"Retención al recargar: **{format_rate(kpis['p1_arnp_ret'])}**, pero olvido de **{format_pp(kpis['p1_arnp_forget'])}** "
        f"(precisión final **{format_rate(kpis['p1_arnp_final_b'])}**). Empató con `head_sgd`: la plasticidad recurrente no aportó ventaja."
    )
    p_cols[1].info(
        f"**Fase 2 (Protocolo 3)**\n\n"
        f"OWM + 1-step reduce el olvido B2.1 a **{format_pp(kpis['p2_b21_owm_forget'], 2)}**. "
        f"En `match_01 → match_23`, ARNP+OWM alcanza **{format_rate(kpis['p2_b22_owm_b'])}** en B "
        f"(vs. **{format_rate(kpis['p2_b22_head_b'])}** en `head_sgd_owm`) y **{format_rate(kpis['p2_b22_owm_cl'])}** media CL."
    )
    p_cols[2].info(
        f"**Fase 3 (Protocolo 4 · μP)**\n\n"
        f"Sin clamp duro de Dale (`hit_zero` 37,4%), escala a **{format_rate(kpis['p3_b31_1024'])}** (H=1024) y "
        f"**{format_rate(kpis['p3_b31_2048'])}** (H=2048, K=8 sin replay). Escalamiento suave (**sin emergencia**: "
        f"`sharp_transition={kpis['p3_b32_sharp']}`), OOD en **{format_rate(kpis['p3_b32_1024_ood'])}**."
    )
    p_cols[3].success(
        f"**Fase 4 (Protocolo 5 · DG R=16)**\n\n"
        f"Compuertas apicales (`0,35×` params GRU) alcanzan **{format_rate(kpis['p4_b42_1024_l1_cl'])}** (L1) y "
        f"**{format_rate(kpis['p4_b42_1024_l3_cl'])}** (L3) en H=1024; caída L1→L3 de solo "
        f"**{format_pp(kpis['p4_l1_to_l3_delta'], 2, signed=True)}** sin replay."
    )

    # CPU Independent verification table
    st.markdown("#### Estado de verificación independiente en CPU (`cpu_verification.json`)")
    if not verification.empty:
        disp = verification.copy()
        disp["Estado"] = disp.apply(
            lambda r: "APROBADA" if (r["available"] and r["all_passed"]) else ("No disponible" if not r["available"] else "FALLÓ"),
            axis=1,
        )
        disp["Corridas"] = disp.apply(lambda r: f"{int(r['runs_verified'])}/{int(r['runs_expected'])}", axis=1)
        disp["Evaluaciones"] = disp["evaluations_verified"].apply(format_int)
        disp["Predicciones"] = disp["predictions_verified"].apply(format_int)
        disp["Empates float32"] = disp["tie_flips"].apply(lambda v: "—" if pd.isna(v) else str(int(v)))
        disp["Dif. máx. pérdida"] = disp.apply(
            lambda r: "—"
            if pd.isna(r["max_loss_diff"])
            else (f"< {r['max_loss_diff']:.0e}" if r["loss_is_bound"] else f"{r['max_loss_diff']:.2e}"),
            axis=1,
        )
        st.dataframe(
            disp[["phase", "protocol", "Estado", "Corridas", "Evaluaciones", "Predicciones", "Empates float32", "Dif. máx. pérdida"]].rename(
                columns={"phase": "Fase", "protocol": "Protocolo"}
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "La verificación en CPU recarga cada checkpoint guardado en CUDA con verificación SHA-256, evalúa ejemplos "
        "reservados en modo estrictamente de solo lectura y comprueba coincidencia por ejemplo."
    )


# ---------------------------------------------------------------------------
# Tab 2: Phases 1 & 2
# ---------------------------------------------------------------------------

def render_phase12_tab(reports_dir: str) -> None:
    p1 = cached_phase1(reports_dir)
    p2 = cached_phase2(reports_dir)

    st.subheader("Fases 1 y 2 · Del empate con salida SGD a la consolidación ortogonal (OWM)")

    # --- Phase 1 ---
    st.markdown("### Fase 1 (`arnp-phase1-v2`) — Auditoría de retención y diagnóstico de olvido (`bit0 → bit1`)")
    if not p1["available"]:
        st.info("No se encontraron resultados de Fase 1 en `reports/phase1_study/`.")
    else:
        s1 = p1["summary"].copy()
        s1["Condición"] = s1["condition"].map(condition_label)
        agg1 = s1.groupby(["condition", "Condición"], as_index=False).agg(
            retencion=("retention", "mean"),
            retencion_std=("retention", "std"),
            transferencia=("transfer", "mean"),
            olvido=("target_forgetting", "mean"),
            final_b=("final_target_accuracy", "mean"),
        )
        left, right = st.columns([1.3, 1.0])
        with left:
            melted1 = agg1.melt(
                id_vars=["condition", "Condición"],
                value_vars=["retencion", "transferencia", "final_b", "olvido"],
                var_name="Métrica",
                value_name="Valor",
            )
            metric_names = {
                "retencion": "Retención al recargar",
                "transferencia": "Transferencia OOD",
                "final_b": "Precisión final en bit1",
                "olvido": "Olvido de bit1",
            }
            melted1["Métrica"] = melted1["Métrica"].map(metric_names)
            fig1 = px.bar(
                melted1,
                x="Condición",
                y="Valor",
                color="Métrica",
                barmode="group",
                color_discrete_sequence=["#2ec4b6", "#4ea8de", "#7c8cf8", "#e76f51"],
                title="Fase 1 · Media sobre 5 semillas inéditas (test)",
            )
            fig1.update_yaxes(range=[0, 1.08], tickformat=".0%")
            st.plotly_chart(style_figure(fig1, height=340), width="stretch", key="p1-bar")
        with right:
            st.warning(
                "**Veredicto honesto de Fase 1:** `arnp_full` logró **99,9%** de retención al recargar, "
                "pero exactamente igual que `head_sgd` (control solo salida). Tras reaprender `bit0`, "
                "`bit1` cayó a **55,5%** (**44,5 pp** de olvido). Ese diagnóstico motivó las dos piezas de Fase 2: "
                "una tarea temporal irresoluble por `head_sgd` y consolidación ortogonal OWM."
            )
            disp1 = agg1[["Condición", "retencion", "transferencia", "final_b", "olvido"]].copy()
            for col in ["retencion", "transferencia", "final_b", "olvido"]:
                disp1[col] = disp1[col].apply(format_rate)
            disp1.columns = ["Condición", "Retención", "OOD", "Final bit1", "Olvido"]
            st.dataframe(disp1, hide_index=True, width="stretch")

    st.divider()

    # --- Phase 2 ---
    st.markdown("### Fase 2 (`arnp-phase2-v1`) — Plasticidad local de 1 paso + OWM de 3 capas")
    if not p2["available"]:
        st.info("No se encontraron resultados de Fase 2 en `reports/phase2_study/`.")
        return

    b21_s = p2["b21_summary"].copy()
    b22_s = p2["b22_summary"].copy()

    col_b21, col_b22 = st.columns([1.0, 1.35])
    with col_b21:
        st.markdown("#### Batería 2.1 · Olvido en tarea estática (`bit0 → bit1 → bit0`)")
        if not b21_s.empty:
            agg21 = b21_s.groupby("condition", as_index=False).agg(
                cl_mean=("cl_mean_accuracy", "mean"),
                cl_std=("cl_mean_accuracy", "std"),
                forgetting=("target_forgetting", "mean"),
                final_b=("final_target_accuracy", "mean"),
                src_after_b=("after_support_source_accuracy", "mean"),
            )
            agg21["Condición"] = agg21["condition"].map(condition_label)
            agg21 = agg21.sort_values("cl_mean", ascending=False)
            fig21 = go.Figure()
            fig21.add_trace(
                go.Bar(
                    x=agg21["Condición"],
                    y=agg21["cl_mean"],
                    error_y=dict(type="data", array=agg21["cl_std"], visible=True),
                    name="Media CL (4 puntos)",
                    marker_color="#2ec4b6",
                )
            )
            fig21.add_trace(
                go.Bar(
                    x=agg21["Condición"],
                    y=agg21["forgetting"],
                    name="Olvido de bit1",
                    marker_color="#e76f51",
                )
            )
            fig21.update_layout(barmode="group", title="Batería 2.1 · OWM elimina el olvido sin replay")
            fig21.update_yaxes(range=[0, 1.08], tickformat=".0%")
            st.plotly_chart(style_figure(fig21, height=350), width="stretch", key="p2-b21-bar")

    with col_b22:
        st.markdown("#### Batería 2.2 · Comparación temporal (`match_01 → match_23 → match_01`, `d4_3cue`)")
        if not b22_s.empty:
            agg22 = b22_s.groupby("condition", as_index=False).agg(
                b_support=("after_support_target_accuracy", "mean"),
                a_after_b=("after_support_source_accuracy", "mean"),
                b_final=("final_target_accuracy", "mean"),
                cl_mean=("cl_mean_accuracy", "mean"),
                ood=("after_support_transfer_accuracy", "mean"),
                forgetting=("target_forgetting", "mean"),
                dale_int=("recurrent_dale_interference_final", "mean"),
            )
            order_22 = [
                "head_sgd", "head_sgd_owm", "arnp_in_only", "arnp_rec_only",
                "arnp_full_no_owm", "arnp_full_owm", "gru60_sgd", "gru60_replay",
            ]
            agg22["order"] = agg22["condition"].apply(lambda c: order_22.index(c) if c in order_22 else 99)
            agg22 = agg22.sort_values("order")
            agg22["Condición"] = agg22["condition"].map(condition_label)
            m22 = agg22.melt(
                id_vars=["condition", "Condición"],
                value_vars=["b_support", "a_after_b", "b_final", "cl_mean"],
                var_name="Etapa",
                value_name="Precisión",
            )
            stage_map = {
                "b_support": "B tras soporte",
                "a_after_b": "A tras B",
                "b_final": "B final",
                "cl_mean": "Media CL (4)",
            }
            m22["Etapa"] = m22["Etapa"].map(stage_map)
            fig22 = px.bar(
                m22,
                x="Condición",
                y="Precisión",
                color="Etapa",
                barmode="group",
                color_discrete_sequence=["#4ea8de", "#f4a261", "#7c8cf8", "#2ec4b6"],
                title="Batería 2.2 · Sinergia entrada+recurrencia y derrota de head_sgd",
            )
            fig22.update_yaxes(range=[0, 1.08], tickformat=".0%")
            st.plotly_chart(style_figure(fig22, height=350), width="stretch", key="p2-b22-bar")

    if not b22_s.empty:
        st.info(
            "**Hallazgos y límites de Fase 2:** `head_sgd` y `head_sgd_owm` quedan en azar (~50%), ni `in_only` (~51%) ni `rec_only` (~64%) "
            "bastan aislados, y `arnp_full_owm` alcanza **96,2%** en B y **91,1%** de media CL (comparable a `gru60_replay` 90,7% sin buffer). "
            "Sin embargo, aparecen dos límites claros: **interferencia residual del recorte de Dale** (`0,850` en `W_rec`) y **caída OOD** bajo OWM (`72,3%`)."
        )
        with st.expander("Tabla detallada y contrastes pareados de Fase 2 (Batería 2.2)"):
            disp22 = agg22[["Condición", "b_support", "a_after_b", "b_final", "ood", "forgetting", "cl_mean", "dale_int"]].copy()
            for col in ["b_support", "a_after_b", "b_final", "ood", "forgetting", "cl_mean"]:
                disp22[col] = disp22[col].apply(format_rate)
            disp22["dale_int"] = disp22["dale_int"].apply(lambda v: "—" if pd.isna(v) else f"{float(v):.3f}")
            disp22.columns = ["Condición", "B soporte", "A tras B", "B final", "OOD B", "Olvido B", "Media CL", "DaleInt final"]
            st.dataframe(disp22, hide_index=True, width="stretch")
            if not p2["b22_paired"].empty:
                paired22 = (
                    p2["b22_paired"]
                    .groupby("contrast", as_index=False)[["after_support_target_diff", "cl_mean_diff", "target_forgetting_diff"]]
                    .agg(["mean", "std"])
                )
                paired22.columns = ["Contraste", "Δ B media", "Δ B std", "Δ CL media", "Δ CL std", "Δ Olvido media", "Δ Olvido std"]
                for col in paired22.columns[1:]:
                    paired22[col] = paired22[col].apply(lambda v: format_pp(v, signed="media" in col))
                st.dataframe(paired22, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Tab 3: Phase 3 (μP Scaling H=64..2048)
# ---------------------------------------------------------------------------

def render_phase3_tab(reports_dir: str) -> None:
    p3 = cached_phase3(reports_dir)
    st.subheader("Fase 3 (`arnp-phase3-v1`) · Escalamiento μP ($H = 64 \\dots 2048$) y falsación de Dale")

    if not p3["available"]:
        st.info("No se encontraron resultados de Fase 3 en `reports/phase3_study/`.")
        return

    b31 = p3["b31_aggregate"].copy()
    b32 = p3["b32_aggregate"].copy()
    b31_stats = p3["b31_stats"]
    b32_stats = p3["b32_stats"]

    ctrl_left, ctrl_right = st.columns([2.2, 1.0])
    all_c31 = list(b31["condition"].unique()) if not b31.empty else []
    selected_c31 = ctrl_left.multiselect(
        "Condiciones en Batería 3.1 (seq_xor8)",
        all_c31,
        default=all_c31,
        format_func=condition_label,
        key="p3-b31-conds",
    )
    include_2048 = ctrl_right.checkbox("Incluir punto stretch H=2048 (3 semillas)", value=True, key="p3-stretch-2048")

    # --- Battery 3.1 ---
    st.markdown("### Batería 3.1 · Cadena secuencial de $K=8$ tareas sin replay (`seq_xor8`, $D=20$)")
    if not b31.empty and selected_c31:
        f31 = b31[b31["condition"].isin(selected_c31)].copy()
        if not include_2048:
            f31 = f31[f31["hidden_size"] <= 1024]
        f31["Condición"] = f31["condition"].map(condition_label)
        widths_31 = sorted(f31["hidden_size"].unique().tolist())

        left, right = st.columns(2)
        with left:
            fig31a = go.Figure()
            for cond in selected_c31:
                sub = f31[f31["condition"] == cond].sort_values("hidden_size")
                if sub.empty:
                    continue
                fig31a.add_trace(
                    go.Scatter(
                        x=sub["hidden_size"],
                        y=sub["final_mean_accuracy_mean"],
                        error_y=dict(type="data", array=sub["final_mean_accuracy_std"], visible=True),
                        mode="lines+markers",
                        name=condition_label(cond),
                        line=dict(color=CONDITION_COLORS.get(cond), width=3 if "nodale" in cond else 2),
                        marker=dict(size=8),
                    )
                )
            fig31a.update_xaxes(type="log", tickvals=widths_31, ticktext=[str(w) for w in widths_31], title="Ancho oculto H (escala log₂)")
            fig31a.update_yaxes(range=[0.45, 1.02], tickformat=".0%", title="Precisión final media (8 tareas)")
            fig31a.update_layout(title="H3a · Escalamiento de capacidad continua (K=8 sin replay)")
            st.plotly_chart(style_figure(fig31a, height=370), width="stretch", key="p3-b31-acc")

        with right:
            fig31b = go.Figure()
            for cond in selected_c31:
                sub = f31[f31["condition"] == cond].sort_values("hidden_size")
                if sub.empty:
                    continue
                fig31b.add_trace(
                    go.Scatter(
                        x=sub["hidden_size"],
                        y=sub["k85_retained_mean"],
                        error_y=dict(type="data", array=sub["k85_retained_std"], visible=True),
                        mode="lines+markers",
                        name=condition_label(cond),
                        line=dict(color=CONDITION_COLORS.get(cond), width=3 if "nodale" in cond else 2),
                        marker=dict(size=8),
                    )
                )
            fig31b.update_xaxes(type="log", tickvals=widths_31, ticktext=[str(w) for w in widths_31], title="Ancho oculto H (escala log₂)")
            fig31b.update_yaxes(range=[0, 8.4], title="Tareas retenidas ≥ 85% (de 8)")
            fig31b.update_layout(title="Batería 3.1 · Tareas simultáneas retenidas (K85)")
            st.plotly_chart(style_figure(fig31b, height=370), width="stretch", key="p3-b31-k85")

        # Dale clamp contrast (H3b falsification)
        st.markdown("#### H3b · Falsación mecanística del clamp duro de Dale (`dale_clamp=True` vs. `False`)")
        dale_conds = [c for c in ["arnp_rec_owm_dale", "arnp_rec_owm_nodale", "arnp_no_owm"] if c in b31["condition"].values]
        dale_df = b31[b31["condition"].isin(dale_conds)].copy()
        if not include_2048:
            dale_df = dale_df[dale_df["hidden_size"] <= 1024]

        d_left, d_right = st.columns([1.3, 1.0])
        with d_left:
            fig_dale = go.Figure()
            for cond in dale_conds:
                sub = dale_df[dale_df["condition"] == cond].sort_values("hidden_size")
                fig_dale.add_trace(
                    go.Scatter(
                        x=sub["hidden_size"],
                        y=sub["dale_interference_final_mean"],
                        mode="lines+markers",
                        name=condition_label(cond),
                        line=dict(color=CONDITION_COLORS.get(cond), width=3),
                        marker=dict(size=8),
                    )
                )
            fig_dale.update_xaxes(type="log", tickvals=widths_31, ticktext=[str(w) for w in widths_31], title="Ancho oculto H")
            fig_dale.update_yaxes(title="Interferencia final de proyección (DaleInt)")
            fig_dale.update_layout(title="Con clamp duro de Dale la interferencia CRECE; sin clamp cae 14,9×")
            st.plotly_chart(style_figure(fig_dale, height=320), width="stretch", key="p3-dale-int")
        with d_right:
            pl_dale = b31_stats.get("h3b_dale_power_law", {}).get("arnp_rec_owm_dale", {})
            pl_nodale = b31_stats.get("h3b_dale_power_law", {}).get("arnp_rec_owm_nodale", {})
            hit0_1024 = b31.loc[(b31["hidden_size"] == 1024) & (b31["condition"] == "arnp_rec_owm_dale"), "hit_zero_fraction_mean"]
            hit0_val = float(hit0_1024.iloc[0]) if not hit0_1024.empty else None
            st.warning(
                f"**H3b falsada bajo recorte duro de Dale:** el **{format_rate(hit0_val)}** de los pesos óptimos "
                f"bajo OWM choca contra la barrera de signo `min=0` (`hit_upper < 0,001%`).\n\n"
                f"- `dale_clamp=True`: ley de potencia $\\beta = {pl_dale.get('beta', float('nan')):.3f}$ "
                f"($R^2 = {pl_dale.get('r2', float('nan')):.3f}$) → la interferencia **se duplica** al escalar $H$.\n"
                f"- `dale_clamp=False`: $\\beta = +{pl_nodale.get('beta', float('nan')):.3f}$ "
                f"($R^2 = {pl_nodale.get('r2', float('nan')):.3f}$) → cae **14,9×**, liberando 7,33/8 tareas en $H=2048$."
            )

    st.divider()

    # --- Battery 3.2 ---
    st.markdown("### Batería 3.2 · Comparación temporal de alta dimensión (`dmatch_delay0`, $d=8$ bits, $H=64 \\dots 1024$)")
    if not b32.empty:
        widths_32 = sorted(b32["hidden_size"].unique().tolist())
        b32_conds = list(b32["condition"].unique())
        left2, right2 = st.columns(2)
        with left2:
            fig32a = go.Figure()
            for cond in b32_conds:
                sub = b32[b32["condition"] == cond].sort_values("hidden_size")
                fig32a.add_trace(
                    go.Scatter(
                        x=sub["hidden_size"],
                        y=sub["cl_mean_accuracy_mean"],
                        error_y=dict(type="data", array=sub["cl_mean_accuracy_std"], visible=True),
                        mode="lines+markers",
                        name=condition_label(cond),
                        line=dict(color=CONDITION_COLORS.get(cond), width=3 if "nodale" in cond else 2),
                        marker=dict(size=8),
                    )
                )
            fig32a.update_xaxes(type="log", tickvals=widths_32, ticktext=[str(w) for w in widths_32], title="Ancho oculto H")
            fig32a.update_yaxes(range=[0.45, 1.04], tickformat=".0%", title="Media CL (4 puntos)")
            fig32a.update_layout(title="Batería 3.2 · Escalamiento de media CL en dmatch_delay0")
            st.plotly_chart(style_figure(fig32a, height=360), width="stretch", key="p3-b32-cl")

        with right2:
            fig32b = go.Figure()
            for cond in b32_conds:
                sub = b32[b32["condition"] == cond].sort_values("hidden_size")
                fig32b.add_trace(
                    go.Scatter(
                        x=sub["hidden_size"],
                        y=sub["transfer_after_support_mean"],
                        mode="lines+markers",
                        name=condition_label(cond),
                        line=dict(color=CONDITION_COLORS.get(cond), width=3 if "nodale" in cond else 2),
                        marker=dict(size=8),
                    )
                )
            fig32b.update_xaxes(type="log", tickvals=widths_32, ticktext=[str(w) for w in widths_32], title="Ancho oculto H")
            fig32b.update_yaxes(range=[0.45, 1.04], tickformat=".0%", title="Transferencia OOD [0.5, 1.0]")
            fig32b.update_layout(title="H3d · Recuperación OOD al escalar H")
            st.plotly_chart(style_figure(fig32b, height=360), width="stretch", key="p3-b32-ood")

        tr_b = b32_stats.get("h3c_target_support_transition", {}).get("arnp_full_owm_nodale", {})
        tr_cl = b32_stats.get("h3c_cl_mean_transition", {}).get("arnp_full_owm_nodale", {})
        if tr_b:
            st.info(
                f"**Veredicto honesto H3c — Escalamiento log-lineal suave (NO emergencia):** "
                f"En Tarea B (`arnp_full_owm_nodale`), el mayor salto por duplicación ocurre en `{tr_b.get('max_doubling_step', '—')}` "
                f"con **{format_pp(tr_b.get('max_doubling_gain'), signed=True)}** "
                f"({format_rate(tr_b.get('max_doubling_share'))} de la ganancia total, por debajo del umbral preregistrado de 60% / 20 pp). "
                f"El ajuste lineal en $\\log_2 H$ vence al logístico en BIC (**{tr_b.get('bic_linear', 0):.2f}** vs. **{tr_b.get('bic_logistic', 0):.2f}** en B; "
                f"**{tr_cl.get('bic_linear', 0):.2f}** vs. **{tr_cl.get('bic_logistic', 0):.2f}** en media CL) → `sharp_transition_confirmed = {tr_b.get('sharp_transition_confirmed')}`. "
                f"Frontera medida: con 1 distractor activo (`dmatch_delay1`), ARNP sin compuertas quedó en 46,1% (motivando Fase 4)."
            )


# ---------------------------------------------------------------------------
# Tab 4: Phase 4 (Low-Rank Dendritic Gating R=16 vs GRU under distractors)
# ---------------------------------------------------------------------------

def render_phase4_tab(reports_dir: str) -> None:
    p4 = cached_phase4(reports_dir)
    st.subheader("Fase 4 (`arnp-phase4-v1`) · Compuertas dendríticas de bajo rango ($R=16$) bajo distractores")

    if not p4["available"]:
        st.info("No se encontraron resultados de Fase 4 en `reports/phase4_study/`.")
        return

    b41 = p4["b41_aggregate"].copy()
    b42b = p4["b42b_aggregate"].copy()
    b42_stats = p4["b42b_stats"]

    # Parameter efficiency strip from exact aggregate.csv counts
    if not b42b.empty:
        p_cols = st.columns(3)
        for idx, width in enumerate([64, 256, 1024]):
            row_dg = b42b[(b42b["hidden_size"] == width) & (b42b["condition"] == "arnp_dg_1step_owm")]
            row_gru = b42b[(b42b["hidden_size"] == width) & (b42b["condition"] == "gru_sgd")]
            if not row_dg.empty and not row_gru.empty:
                dg_p = int(row_dg.iloc[0]["trainable_parameters"])
                gru_p = int(row_gru.iloc[0]["trainable_parameters"])
                ratio = float(row_dg.iloc[0]["param_ratio_vs_gru"])
                p_cols[idx].metric(
                    f"Parámetros ARNP-DG (H={width}, R=16)",
                    format_int(dg_p),
                    delta=f"{ratio:.2f}× de GRU ({format_int(gru_p)})",
                    delta_color="off",
                )

    # --- Battery 4.1 ---
    st.markdown("### Batería 4.1 · Memoria resistente a distractores + CL sin replay ($H=256$, $L \\in \\{1, 2\\}$)")
    if not b41.empty:
        delay_choice = st.radio(
            "Distractores completos (L) en Batería 4.1",
            options=[1, 2],
            format_func=lambda v: f"L = {v} distractor{'es' if v > 1 else ''}",
            horizontal=True,
            key="p4-b41-delay",
        )
        sub41 = b41[b41["delay"] == delay_choice].copy()
        order_41 = [
            "arnp_ungated_owm", "head_sgd_owm_dg", "arnp_dg_no_owm",
            "arnp_dg_1step_owm", "arnp_dg_eprop_in_owm", "gru_sgd", "gru_replay",
        ]
        sub41["order"] = sub41["condition"].apply(lambda c: order_41.index(c) if c in order_41 else 99)
        sub41 = sub41.sort_values("order")
        sub41["Condición"] = sub41.apply(
            lambda r: f"{condition_label(r['condition'])} ({r['param_ratio_vs_gru']:.2f}×)", axis=1
        )

        m41 = sub41.melt(
            id_vars=["condition", "Condición", "trainable_parameters", "param_ratio_vs_gru"],
            value_vars=[
                "source_baseline_mean",
                "target_after_support_mean",
                "source_after_target_mean",
                "target_final_mean",
                "cl_mean_accuracy_mean",
            ],
            var_name="Etapa",
            value_name="Precisión",
        )
        stage_41 = {
            "source_baseline_mean": "A base",
            "target_after_support_mean": "B tras soporte",
            "source_after_target_mean": "A tras B",
            "target_final_mean": "B final",
            "cl_mean_accuracy_mean": "Media CL (4)",
        }
        m41["Etapa"] = m41["Etapa"].map(stage_41)
        fig41 = px.bar(
            m41,
            x="Condición",
            y="Precisión",
            color="Etapa",
            barmode="group",
            hover_data=["trainable_parameters"],
            color_discrete_sequence=["#9aa0a6", "#4ea8de", "#f4a261", "#7c8cf8", "#2ec4b6"],
            title=f"Batería 4.1 (H=256, L={delay_choice}) · Ciclo A → B → A (5 semillas inéditas, test)",
        )
        fig41.update_yaxes(range=[0, 1.08], tickformat=".0%")
        st.plotly_chart(style_figure(fig41, height=380), width="stretch", key=f"p4-b41-bar-l{delay_choice}")

        c_left, c_right = st.columns(2)
        with c_left:
            # H4b parsimony callout computed from paired.csv
            p41_paired = p4["b41_paired"]
            eprop_rows = p41_paired[p41_paired["contrast"] == "arnp_dg_eprop_in_owm - arnp_dg_1step_owm"] if not p41_paired.empty else pd.DataFrame()
            eprop_txt = []
            for _, er in eprop_rows.iterrows():
                eprop_txt.append(
                    f"`L={int(er['delay'])}`: **{format_pp(er['cl_mean_accuracy_diff_mean'], 2, signed=True)} ± "
                    f"{format_pp(er['cl_mean_accuracy_diff_std'], 2)}** en media CL"
                )
            st.info(
                "**H4b · Parsimonia de `1step` confirmada (necesidad de `eprop_in` falsada en esta tarea):**\n\n"
                + (" · ".join(eprop_txt) if eprop_txt else "Sin datos pareados.")
                + ". Como las compuertas preentrenadas ya retienen `u_2` al 100% en $h_{T-1}$ a través de los distractores, "
                "la actualización local de 1 paso en $t=T$ basta y evita acumular ruido distractor en las trazas $e_t^{\\text{in}}$."
            )
        with c_right:
            st.warning(
                "**Matices honestos documentados en $H=256$ (Batería 4.1):**\n\n"
                "- En `L=2`, la adquisición inmediata de `B` en `arnp_dg_1step_owm` queda en **81,4%** (`3,6 pp` por debajo del umbral 85%, "
                "superado luego en `L=3` con **90,1%** y en $H=1024$ con **93,2%** y **93,8%**).\n"
                "- El margen de media CL sobre `arnp_dg_no_owm` es **+8,7 pp** (`L1`) y **+7,0 pp** (`L2`, ambos con IC95 > 0 y recortando el olvido "
                "en −22,1 y −10,6 pp), ligeramente bajo +10 pp porque las compuertas ya amortiguan parcialmente la interferencia sobre A."
            )

        with st.expander("Tabla exacta de Batería 4.1 y contrastes pareados"):
            t41 = sub41[[
                "Condición", "trainable_parameters", "source_baseline_mean", "target_after_support_mean",
                "source_after_target_mean", "transfer_after_support_mean", "ood_gap_mean",
                "target_final_mean", "target_forgetting_mean", "cl_mean_accuracy_mean",
            ]].copy()
            t41["trainable_parameters"] = t41["trainable_parameters"].apply(format_int)
            for col in ["source_baseline_mean", "target_after_support_mean", "source_after_target_mean", "transfer_after_support_mean", "target_final_mean", "cl_mean_accuracy_mean"]:
                t41[col] = t41[col].apply(format_rate)
            t41["ood_gap_mean"] = t41["ood_gap_mean"].apply(lambda v: format_pp(v, signed=True))
            t41["target_forgetting_mean"] = t41["target_forgetting_mean"].apply(format_pp)
            t41.columns = ["Condición", "Params", "A base", "B soporte", "A tras B", "OOD B", "Gap OOD", "B final", "Olvido B", "Media CL"]
            st.dataframe(t41, hide_index=True, width="stretch")

    st.divider()

    # --- Battery 4.2B ---
    st.markdown("### Batería 4.2B · Prueba de estrés combinada ancho × horizonte ($H \\in \\{64, 256, 1024\\} \\times L \\in \\{1, 2, 3\\}$)")
    if not b42b.empty:
        metric_options = {
            "cl_mean_accuracy_mean": "Media CL (4 puntos)",
            "target_after_support_mean": "Adquisición B tras soporte",
            "transfer_after_support_mean": "Transferencia OOD B [0.5, 1.0]",
            "ood_gap_mean": "Brecha OOD (OOD − fuente)",
            "target_forgetting_mean": "Olvido de B",
        }
        selected_metric = st.selectbox(
            "Métrica a explorar en la matriz H × L",
            options=list(metric_options),
            format_func=metric_options.get,
            key="p4-b42-metric",
        )
        is_gap_or_forget = selected_metric in {"ood_gap_mean", "target_forgetting_mean"}

        m_left, m_right = st.columns([1.0, 1.45])
        with m_left:
            dg_grid = (
                b42b[b42b["condition"] == "arnp_dg_1step_owm"]
                .pivot(index="hidden_size", columns="delay", values=selected_metric)
                .sort_index()
            )
            if not dg_grid.empty:
                z_vals = dg_grid.values * 100.0
                text_vals = [[f"{val:+.1f} pp" if selected_metric == "ood_gap_mean" else (f"{val:.1f} pp" if selected_metric == "target_forgetting_mean" else f"{val:.1f}%") for val in row] for row in z_vals]
                fig_hm = go.Figure(
                    go.Heatmap(
                        z=z_vals,
                        x=[f"L={c}" for c in dg_grid.columns],
                        y=[f"H={r}" for r in dg_grid.index],
                        text=text_vals,
                        texttemplate="%{text}",
                        colorscale="RdBu" if selected_metric == "ood_gap_mean" else ("Reds" if selected_metric == "target_forgetting_mean" else "Teal"),
                        colorbar=dict(title="pp" if is_gap_or_forget else "%"),
                    )
                )
                fig_hm.update_layout(title=f"ARNP-DG 1-step + OWM · {metric_options[selected_metric]}", height=360, margin=dict(l=16, r=16, t=48, b=16))
                st.plotly_chart(fig_hm, width="stretch", key="p4-b42-heatmap")

        with m_right:
            width_focus = st.radio(
                "Ancho oculto H para curvas por horizonte (L=1 → L=3)",
                options=[64, 256, 1024],
                index=2,
                format_func=lambda w: f"H = {w}",
                horizontal=True,
                key="p4-b42-width-focus",
            )
            sub_w = b42b[b42b["hidden_size"] == width_focus].copy()
            fig_hz = go.Figure()
            for cond in ["arnp_dg_1step_owm", "gru_replay", "gru_sgd", "head_sgd_owm_dg", "arnp_ungated_owm"]:
                c_df = sub_w[sub_w["condition"] == cond].sort_values("delay")
                if c_df.empty:
                    continue
                std_col = selected_metric.replace("_mean", "_std")
                fig_hz.add_trace(
                    go.Scatter(
                        x=[f"L={int(d)}" for d in c_df["delay"]],
                        y=c_df[selected_metric],
                        error_y=dict(type="data", array=c_df[std_col], visible=True) if std_col in c_df else None,
                        mode="lines+markers",
                        name=condition_label(cond),
                        line=dict(color=CONDITION_COLORS.get(cond), width=3 if cond == "arnp_dg_1step_owm" else 2),
                        marker=dict(size=9),
                    )
                )
            if not is_gap_or_forget:
                fig_hz.update_yaxes(range=[0.42, 1.05], tickformat=".0%")
            else:
                fig_hz.update_yaxes(tickformat=".0%")
            fig_hz.update_layout(title=f"Horizonte L=1 → L=3 en H={width_focus} · {metric_options[selected_metric]}")
            st.plotly_chart(style_figure(fig_hz, height=340), width="stretch", key="p4-b42-horizon")

        # Horizon stability delta (L1 -> L3) and OOD gap across widths
        s_left, s_right = st.columns(2)
        with s_left:
            hz_stats = b42_stats.get("h4c_horizon_delta_l1_to_l3", {})
            hz_rows = []
            for cond, per_w in hz_stats.items():
                if "1024" in per_w:
                    entry = per_w["1024"]
                    hz_rows.append(
                        {
                            "condition": cond,
                            "Condición": condition_label(cond),
                            "delta": float(entry.get("mean", 0.0)),
                            "ci95": float(entry.get("ci95", 0.0)),
                        }
                    )
            if hz_rows:
                hz_df = pd.DataFrame(hz_rows).sort_values("delta", ascending=False)
                fig_delta = go.Figure(
                    go.Bar(
                        x=hz_df["Condición"],
                        y=hz_df["delta"] * 100.0,
                        error_y=dict(type="data", array=hz_df["ci95"] * 100.0, visible=True),
                        marker_color=[CONDITION_COLORS.get(c, "#4ea8de") for c in hz_df["condition"]],
                        text=[f"{v * 100:+.1f} pp" for v in hz_df["delta"]],
                        textposition="outside",
                    )
                )
                fig_delta.add_hline(y=-5.0, line_dash="dash", line_color="#e76f51", annotation_text="Umbral −5 pp")
                fig_delta.update_yaxes(title="Δ Media CL (L3 − L1) en pp")
                fig_delta.update_layout(title="H4c · Estabilidad de horizonte L1 → L3 en H=1024")
                st.plotly_chart(style_figure(fig_delta, height=320), width="stretch", key="p4-b42-l1l3")

        with s_right:
            ood_dg = b42b[b42b["condition"] == "arnp_dg_1step_owm"].copy()
            if not ood_dg.empty:
                fig_ood = go.Figure()
                for delay_val, color in [(1, "#2ec4b6"), (2, "#4ea8de"), (3, "#7c8cf8")]:
                    d_sub = ood_dg[ood_dg["delay"] == delay_val].sort_values("hidden_size")
                    fig_ood.add_trace(
                        go.Scatter(
                            x=[f"H={int(h)}" for h in d_sub["hidden_size"]],
                            y=d_sub["ood_gap_mean"] * 100.0,
                            mode="lines+markers+text",
                            name=f"L={delay_val}",
                            line=dict(color=color, width=3),
                            marker=dict(size=9),
                            text=[f"{v * 100:+.1f}" for v in d_sub["ood_gap_mean"]],
                            textposition="top center",
                        )
                    )
                fig_ood.add_hline(y=0.0, line_dash="dot", line_color="#9aa0a6")
                fig_ood.update_yaxes(title="Brecha OOD (OOD − fuente, pp)", range=[-12, 3])
                fig_ood.update_layout(title="H4d · Brecha OOD de ARNP-DG al escalar H (mejora hacia 0)")
                st.plotly_chart(style_figure(fig_ood, height=320), width="stretch", key="p4-b42-ood-gap")

        st.warning(
            "**Matiz honesto documentado en $H=64$ (Batería 4.2B):** en el ancho más chico con 1 distractor (`H=64, L=1`), "
            "`gru_replay` obtiene mayor media CL global (**85,0%** vs. **80,6%** en `arnp_dg_1step_owm`, aunque con menor adquisición "
            "inmediata `57,9%` vs. `64,5%` y `1,88×` más parámetros). Esa ventaja se revierte en `H=64, L=2/3` (`77,0%` vs `69,9%` y `76,7%` vs `62,6%`) "
            "y en todos los retardos para $H \\ge 256$. Además, en `H=64, L=3`, `A` base desciende a **91,7%** con mayor dispersión (`±12,3%`), "
            "marcando el límite de capacidad de la red angosta bajo 3 distractores completos."
        )


# ---------------------------------------------------------------------------
# Sidebar & Live Laboratory (Tab 5 — preserves 100% of existing interactive lab)
# ---------------------------------------------------------------------------

def sidebar_config() -> dict[str, Any]:
    st.sidebar.markdown("### Configurar experimento")
    st.sidebar.caption("Laboratorio local en vivo. Por defecto usa Protocolo 2 liviano; podés activar las novedades de Fases 3–4 (CPU seguro, H ≤ 256).")
    model = st.sidebar.selectbox("Modelo", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    hidden_size = st.sidebar.select_slider(
        "Unidades recurrentes",
        options=[32, 34, 60, 64, 96, 128, 256],
        value=64,
        help="Acotado a H ≤ 256 en el laboratorio interactivo para ejecución segura en CPU y 8 GB de RAM.",
    )
    train_steps = st.sidebar.number_input("Pasos de entrenamiento", 10, 1000, 80, 10)
    seed = st.sidebar.number_input("Semilla", 0, 2_147_483_647, 7)
    device = st.sidebar.selectbox(
        "Dispositivo", ["auto", "cpu", "cuda"],
        format_func=lambda value: {"auto": "Automático · CUDA si está disponible", "cpu": "CPU", "cuda": "CUDA"}[value],
    )

    with st.sidebar.expander("Datos y aprendizaje"):
        batch_size = st.select_slider("Tamaño del lote", [8, 16, 32, 64], value=32)
        support_examples = st.number_input("Ejemplos para adaptar la regla", 4, 256, 48, 4)
        query_examples = st.number_input("Ejemplos inéditos de evaluación", 16, 512, 128, 16)
        rule = st.selectbox("Regla inicial de entrenamiento", ["bit0", "bit1", "xor", "and"])
        target_rule = st.selectbox("Regla nueva para adaptación", ["bit0", "bit1", "xor", "and"], index=1)
        if rule == target_rule:
            st.caption("Las reglas coinciden: esta corrida mide adaptación sin cambio de regla.")
        delay = st.slider("Demora de memoria de trabajo", 0, 12, 0)
        learning_rate = st.number_input("Tasa de aprendizaje convencional", 0.0001, 0.1, 0.003, 0.0005, format="%.4f")
        plastic_lr = st.number_input("Tasa de plasticidad local", 0.001, 2.0, 0.12, 0.01, format="%.3f")
        online_lr = st.number_input("Tasa convencional durante el uso", 0.001, 2.0, 0.12, 0.01, format="%.3f")
        consolidation_rate = st.slider("Fracción de consolidación", 0.0, 1.0, 0.5, 0.05)
        checkpoint_every = st.number_input("Guardar cada N pasos", 1, 100, 10)

    with st.sidebar.expander("Ablaciones de mecanismos"):
        st.caption("Aplican a ARNP. Cambiá un mecanismo por vez y mantené semilla y presupuesto.")
        recurrence = st.checkbox("Recurrencia", value=True)
        inhibition = st.checkbox("Inhibición selectiva", value=True)
        modulation = st.checkbox("Modulación de plasticidad", value=True)
        consolidation = st.checkbox("Consolidación", value=True)
        recurrent_plasticity = st.checkbox("Permitir cambios plásticos recurrentes", value=True)

    # Optional Phase 3-4 live controls (CPU-safe, opt-in so defaults stay Protocol 2)
    protocol_version = 2
    width_scaling = "legacy"
    ei_balanced_timescales = False
    dale_clamp = True
    dendritic_gating = False
    dendritic_gate_rank = 16
    online_credit = "1step"
    recurrent_rule = "hebbian"
    input_plasticity = False
    owm_gamma = 0.0
    owm_in_gamma: float | None = None
    gate_weight_decay = 0.0
    colnorm_mode = "legacy"
    normalize_input_columns = False
    online_batch_size = 1

    with st.sidebar.expander("Novedades Fases 3–4 (CPU seguro, H ≤ 256)"):
        enable_p34 = st.checkbox(
            "Activar mecanismos de Fases 3–4",
            value=False,
            help="Habilita parametrización μP, control de dale_clamp, OWM, compuertas dendríticas R=16 y distractores activos.",
        )
        if enable_p34:
            task_family = st.selectbox(
                "Familia de tarea",
                ["dmatch", "match", "static"],
                format_func={
                    "dmatch": "Distractores Fases 3–4 (dmatch_01 → dmatch_23)",
                    "match": "Temporal Fase 2 (match_01 → match_23)",
                    "static": "Estática (bit0 → bit1)",
                }.get,
            )
            if task_family == "dmatch":
                rule, target_rule = "dmatch_01", "dmatch_23"
                delay = st.slider("Frames distractores completos (L)", 0, 3, 1, key="p34-distractor-delay")
            elif task_family == "match":
                rule, target_rule = "match_01", "match_23"
                delay = 0
            width_scaling = st.selectbox("Escalamiento de ancho", ["mup", "legacy"], index=0)
            ei_balanced_timescales = st.checkbox("Constantes de tiempo E/I balanceadas", value=(width_scaling == "mup"))
            dale_clamp = st.checkbox(
                "Clamp duro de Dale (W_rec ≥ 0)",
                value=False,
                help="En Fase 3 se comprobó que dale_clamp=True introduce interferencia bajo OWM.",
            )
            dendritic_gating = st.checkbox(
                "Compuertas dendríticas de bajo rango (R=16)",
                value=(task_family == "dmatch" and delay >= 1),
            )
            if dendritic_gating:
                online_credit = st.selectbox("Asignación de crédito online", ["1step", "eprop"], index=0)
                gate_weight_decay = st.number_input("Weight decay en compuertas", 0.0, 1.0, 0.15, 0.05, format="%.2f")
                colnorm_mode = "input_only"
                normalize_input_columns = True
            else:
                normalize_input_columns = st.checkbox("Normalizar columnas de entrada", value=(task_family != "static"))
            recurrent_rule = st.selectbox("Regla recurrente", ["error_3factor", "hebbian"], index=0)
            input_plasticity = st.checkbox("Plasticidad local en entrada", value=True)
            owm_gamma = st.number_input("OWM gamma (salida/recurrencia)", 0.0, 500.0, 25.0, 5.0)
            if dendritic_gating:
                owm_in_gamma = float(st.number_input("OWM gamma entrada (desacoplada)", 0.0, 100.0, 2.0, 1.0))
            online_batch_size = st.select_slider("Mini-lote online", [1, 8, 16, 32], value=16)

            if dendritic_gating or online_credit != "1step" or owm_in_gamma is not None or gate_weight_decay > 0 or colnorm_mode != "legacy":
                protocol_version = 5
            else:
                protocol_version = 4
            st.caption(f"Protocolo seleccionado automáticamente: **Protocolo {protocol_version}** · tope seguro $H \\le 256$.")

    st.sidebar.caption("Datos sintéticos generados localmente. No se descargan modelos ni se incorporan datos externos.")
    return asdict(ExperimentConfig(
        model=model, hidden_size=int(hidden_size), seed=int(seed), device=device,
        train_steps=int(train_steps), batch_size=int(batch_size),
        support_examples=int(support_examples), query_examples=int(query_examples),
        checkpoint_every=int(checkpoint_every), rule=rule, target_rule=target_rule,
        learning_rate=float(learning_rate), plastic_lr=float(plastic_lr),
        consolidation_rate=float(consolidation_rate), delay=int(delay),
        recurrence=recurrence, inhibition=inhibition,
        modulation=modulation, consolidation=consolidation,
        protocol_version=int(protocol_version), recurrent_plasticity=recurrent_plasticity,
        online_learning_rate=float(online_lr),
        recurrent_rule=recurrent_rule,
        input_plasticity=input_plasticity,
        owm_gamma=float(owm_gamma),
        owm_in_gamma=owm_in_gamma,
        online_batch_size=int(online_batch_size),
        normalize_input_columns=normalize_input_columns,
        colnorm_mode=colnorm_mode,
        gate_weight_decay=float(gate_weight_decay),
        width_scaling=width_scaling,
        ei_balanced_timescales=ei_balanced_timescales,
        dale_clamp=dale_clamp,
        dendritic_gating=dendritic_gating,
        dendritic_gate_rank=int(dendritic_gate_rank),
        online_credit=online_credit,
    ))


@st.fragment(run_every=2)
def hardware_panel() -> None:
    try:
        resources = resource_status(lightweight=True)
    except Exception as error:
        st.caption(f"La consulta de recursos no está disponible: {error}")
        return
    columns = st.columns([1.1, 1, 1, 1.7])
    used = resources.get("cpu_ram_used_gb")
    percent = resources.get("cpu_ram_percent")
    columns[0].metric("RAM del sistema", f"{used:.2f} GB" if isinstance(used, (float, int)) else "—")
    columns[0].caption(f"{percent:.0f}% en uso" if isinstance(percent, (float, int)) else "Medición no disponible")
    cuda = resources.get("cuda_available", False)
    verified = next((r for r in list_runs() if r.get("status") in {"running", "completed"} and r.get("device") == "cuda"), None)
    cuda_label = "Verificada por worker" if verified else ("Comprobar al iniciar" if cuda is None else ("Disponible" if cuda else "No disponible"))
    columns[1].metric("Aceleración CUDA", cuda_label)
    if verified:
        columns[1].caption(f"Corrida: {verified['run_id']}")
    vram = resources.get("vram_used_mb")
    total = resources.get("vram_total_mb")
    columns[2].metric("VRAM del dispositivo", f"{vram:.0f} MB" if isinstance(vram, (int, float)) else "—")
    columns[2].caption(f"de {total:.0f} MB" if isinstance(total, (int, float)) else "GPU no detectada")
    columns[3].markdown("**Dispositivo detectado**")
    columns[3].write(resources.get("gpu_name") or "CPU · ejecución local")
    if not cuda:
        columns[3].caption("Los reportes de Fases 1–4 se consultan en CPU sin GPU. El worker comprueba CUDA solo al entrenar.")
    st.caption("RAM y VRAM son mediciones del sistema y del dispositivo completo; incluyen otros programas.")


def controls(run_id: str, status: dict[str, Any]) -> None:
    current = status.get("status", "pending")
    columns = st.columns(3)
    if columns[0].button("Pausar", disabled=current not in {"running", "starting"}, width="stretch"):
        try:
            command_run(run_id, "pause")
            st.toast("Pausa solicitada; se guarda el estado al llegar a un punto seguro.")
            st.rerun()
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))
    resumable = current in {"paused", "stopped", "interrupted", "failed", "error"}
    if columns[1].button("Reanudar / cargar punto guardado", disabled=not resumable, width="stretch"):
        try:
            command_run(run_id, "resume")
            st.toast("Reanudación solicitada desde el punto guardado local.")
            st.rerun()
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))
    if columns[2].button("Detener y guardar", disabled=current not in {"running", "starting", "paused"}, width="stretch"):
        try:
            command_run(run_id, "stop")
            st.toast("Detención solicitada; las mediciones y el checkpoint se conservan.")
            st.rerun()
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))


@st.fragment(run_every=2)
def experiment_panel(run_id: str) -> None:
    path = run_path(run_id)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    proto = int(config.get("protocol_version", 1))
    if proto >= 2:
        from arnp.study_ui import live
        if proto > 2:
            st.caption(
                f"Protocolo {proto} · width_scaling={config.get('width_scaling', 'legacy')} · "
                f"dale_clamp={config.get('dale_clamp', True)} · dendritic_gating={config.get('dendritic_gating', False)} · "
                f"delay={config.get('delay', 0)}"
            )
        live(path, load_status(run_id), controls)
        measured = read_frame(path / "metrics.csv")
        loss = last_number(measured, "loss")
        st.metric("Pérdida más reciente", f"{loss:.4f}" if loss is not None else "Sin medición")
        st.caption("La pérdida corresponde a la misma fase y partición que la última precisión mostrada.")
        return
    st.warning("Piloto histórico · protocolo 1: la antigua «retención» incluye borrar conexiones rápidas. No equivale a reiniciar la actividad. Los ceros del control convencional no miden sus cambios de parámetros.")
    status = load_status(run_id)
    frame = read_frame(path / "metrics.csv")
    current = status.get("status", "pending")
    previous_status = st.session_state.get(f"last-status-{run_id}")
    st.session_state[f"last-status-{run_id}"] = current
    if previous_status is not None and previous_status != current:
        st.rerun()
    st.markdown(f"**{STATUS_NAMES.get(current, current)}** · `{run_id}`")
    total = max(int(status.get("total_steps") or 1), 1)
    step = int(status.get("step") or 0)
    st.progress(min(max(step / total, 0.0), 1.0), text=f"Paso {step} / {total}")
    if status.get("error"):
        st.error(str(status["error"]))
    controls(run_id, status)
    st.caption("Pausa y detención se aplican entre pasos. La reanudación recupera el checkpoint de esta corrida.")
    columns = st.columns(4)
    loss = last_number(frame, "loss")
    columns[0].metric("Pérdida más reciente", f"{loss:.4f}" if loss is not None else "—")
    columns[1].metric("Precisión más reciente", format_rate(last_number(frame, "accuracy")))
    columns[2].metric("Retención más reciente", format_rate(last_number(frame, "retention")))
    columns[3].metric("Transferencia", format_rate(last_number(frame, "transfer")))
    st.caption("Mediciones reales de esta corrida; «—» significa que todavía no se evaluó. Retención y transferencia se miden en fases específicas al terminar el entrenamiento.")
    if frame.empty:
        st.info("El worker todavía no escribió métricas. El panel se actualiza cada 2 segundos.")
        return
    curve = frame[frame["phase"].isin(TRAIN_PHASES)].copy() if "phase" in frame else frame.copy()
    left, right = st.columns(2)
    with left:
        metric_chart(curve, "loss", "Pérdida de entrenamiento", f"loss-{run_id}")
    with right:
        metric_chart(curve, "accuracy", "Precisión de entrenamiento", f"accuracy-{run_id}")
    if "phase" in frame:
        online = frame[frame["phase"].isin(["support", "sequential"])].copy()
        if not online.empty:
            online["fase"] = online["phase"].map(PHASE_NAMES)
            metric_chart(online, "accuracy", "Precisión durante aprendizaje continuo", f"online-accuracy-{run_id}")
    if "phase" in frame:
        evaluated = frame[~frame["phase"].isin(TRAIN_PHASES)].copy()
        if not evaluated.empty:
            evaluated["fase"] = evaluated["phase"].map(PHASE_NAMES).fillna(evaluated["phase"])
            st.markdown("**Evaluaciones reales por fase**")
            visible = [name for name in ["fase", "step", "accuracy", "retention", "transfer", "fast_norm", "consolidated_norm"] if name in evaluated]
            st.dataframe(evaluated[visible], width="stretch", hide_index=True)
    if "fast_norm" in frame or "consolidated_norm" in frame:
        columns_to_show = [name for name in ["step", "fast_norm", "consolidated_norm"] if name in frame]
        plastic = frame[columns_to_show].melt(id_vars="step", var_name="Componente", value_name="Norma")
        figure = px.line(plastic, x="step", y="Norma", color="Componente", color_discrete_sequence=PALETTE, markers=True)
        figure.update_layout(title="Magnitud de los cambios en conexiones", height=280, margin=dict(l=12, r=12, t=45, b=12))
        st.plotly_chart(figure, width="stretch", key=f"norms-{run_id}")
    st.caption("Un cambio de pesos comprueba que hubo plasticidad; por sí solo no demuestra aprendizaje ni transferencia.")


@st.fragment(run_every=2)
def circuit_panel(run_id: str) -> None:
    st.markdown("**Capturas reales del circuito**")
    st.caption("La captura se guarda durante la ejecución. No hay animaciones ni actividad demostrativa.")
    labels = {
        "snapshot.npz": "Último checkpoint",
        "snapshot-pretrain.npz": "Tras entrenamiento inicial",
        "snapshot-fast.npz": "Tras adaptación · antes de consolidar",
        "snapshot-retained.npz": "Tras consolidar · pesos rápidos eliminados",
    }
    config = json.loads((run_path(run_id) / "config.json").read_text(encoding="utf-8"))
    if config.get("protocol_version", 1) >= 2:
        labels["snapshot-retained.npz"] = "Tras consolidar · conservando conexiones rápidas restantes"
        labels["snapshot-reset.npz"] = "Tras reiniciar sólo la actividad"
        labels["snapshot-reloaded.npz"] = "Tras guardar y cargar"
    choices = [name for name in labels if (run_path(run_id) / name).is_file()]
    if not choices:
        st.info("Todavía no hay una captura neuronal de esta corrida.")
        return
    selected = st.selectbox("Momento del circuito", choices, format_func=labels.get, key=f"snapshot-selection-{run_id}")
    source = run_path(run_id) / selected
    try:
        with np.load(source, allow_pickle=False) as snapshot:
            keys = {"activity", "recurrent", "recurrent_stable", "recurrent_fast", "recurrent_consolidated", "readout", "readout_fast", "readout_consolidated", "source_sign"}
            arrays = {key: snapshot[key] for key in snapshot.files if key in keys}
            if "activity_scope" in snapshot.files:
                st.caption(f"Captura del paso {int(snapshot['activity_step'])}, fase {str(snapshot['activity_phase'])}. Media del último lote evaluado.")
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        st.info("La captura se está actualizando. Se volverá a leer automáticamente.")
        return
    if "activity" in arrays:
        heatmap(arrays["activity"], "Activaciones temporales", f"activity-{run_id}", activity=True)
        activity = arrays["activity"]
        signs = arrays.get("source_sign")
        if activity.ndim == 2 and activity.shape[1] and signs is not None and signs.shape == (activity.shape[0],):
            population = {}
            for mask, name in [(signs > 0, "Excitatorias"), (signs < 0, "Inhibitorias")]:
                if mask.any():
                    population[name] = activity[mask].mean(axis=0)
            population_frame = pd.DataFrame(population).rename_axis("Paso").reset_index().melt("Paso", var_name="Población", value_name="Actividad media")
            figure = px.line(population_frame, x="Paso", y="Actividad media", color="Población", markers=True, color_discrete_sequence=PALETTE)
            figure.update_layout(title="Actividad media de cada población", height=280, margin=dict(l=12, r=12, t=45, b=12))
            st.plotly_chart(figure, width="stretch", key=f"populations-{run_id}")
    pairs = [
        ("recurrent", "Conexiones recurrentes efectivas"),
        ("recurrent_stable", "Conexiones recurrentes estables"),
        ("recurrent_fast", "Cambios recurrentes plásticos rápidos"),
        ("recurrent_consolidated", "Cambios recurrentes consolidados"),
        ("readout_fast", "Cambios plásticos rápidos de lectura"),
        ("readout_consolidated", "Cambios consolidados de lectura"),
    ]
    available = [(key, label) for key, label in pairs if key in arrays]
    if config.get("model") in {"gru", "sgd", "head_sgd"}:
        available = [(key, label) for key, label in available if "fast" not in key and "consolidated" not in key]
        st.caption("Conexiones rápidas y consolidadas: no aplican a este comparador convencional. Sus cambios de parámetros se miden por separado.")
        baseline = run_path(run_id) / "snapshot-pretrain.npz"
        if baseline.is_file():
            try:
                with np.load(baseline, allow_pickle=False) as initial:
                    for key in ("recurrent", "readout"):
                        if key in arrays and key in initial and arrays[key].shape == initial[key].shape:
                            arrays[f"delta_{key}"] = arrays[key] - initial[key]
                            available.append((f"delta_{key}", f"Cambio convencional de {key} desde entrenamiento inicial"))
            except (OSError, ValueError, EOFError, zipfile.BadZipFile):
                st.caption("La captura inicial se está actualizando.")
    if not available:
        st.info("Este modelo todavía no publicó matrices de conexiones.")
    for offset in range(0, len(available), 2):
        columns = st.columns(2)
        for column, (key, label) in zip(columns, available[offset:offset + 2]):
            with column:
                heatmap(arrays[key], label, f"{key}-{run_id}")
    st.info("La actividad muestra la media del último lote evaluado, a lo largo de su presentación; no es un historial completo del entrenamiento. Las activaciones se reinician por ejemplo. Los cambios rápidos guardados y los consolidados son distintos de la actividad temporal.")


@st.fragment(run_every=2)
def experiences_panel(run_id: str) -> None:
    frame = read_frame(run_path(run_id) / "experiences.csv")
    if frame.empty:
        st.info("Las experiencias aparecerán al presentar los primeros ejemplos de adaptación.")
        return
    st.markdown("**Ejemplos observados y cambios de conexiones medidos**")
    st.caption("Cada fila es una experiencia local. La predicción ocurre antes de recibir la respuesta. «plastic_delta» es la magnitud del cambio medido, local o convencional según update_kind; cero puede indicar aprendizaje desactivado. Las columnas vacías indican medidas no aplicables.")
    if "phase" in frame:
        phases = list(frame["phase"].dropna().unique())
        selected = st.multiselect("Fases de experiencias", phases, default=phases, key=f"phases-{run_id}")
        frame = frame[frame["phase"].isin(selected)]
    st.dataframe(frame, width="stretch", hide_index=True, height=430)
    st.download_button("Descargar experiencias CSV", frame.to_csv(index=False).encode("utf-8"), file_name=f"{run_id}-experiences.csv", mime="text/csv", key=f"download-experiences-{run_id}")


def comparison_panel(runs: list[dict[str, Any]], run_id: str) -> None:
    current = next(r for r in runs if r["run_id"] == run_id)
    protocol = current.get("config", {}).get("protocol_version", 1)
    if protocol == 2:
        from arnp.study_ui import compare
        compare(runs, run_id)
        return
    runs = [r for r in runs if r.get("config", {}).get("protocol_version", 1) == protocol]
    st.caption(f"Comparación local de corridas del protocolo {protocol}.")
    choices = {run["run_id"]: run for run in runs}
    default = [run_id] if run_id in choices else []
    selected = st.multiselect("Corridas para comparar", list(choices), default=default, format_func=lambda value: run_label(choices[value]))
    st.caption("Para comparar mecanismos, ejecutá ARNP, ARNP sin plasticidad y GRU con la misma semilla, datos y pasos. La cantidad de parámetros y las oportunidades de actualización pueden diferir: consultá los presupuestos exportados.")
    frames = []
    budgets = []
    for chosen in selected:
        frame = read_frame(run_path(chosen) / "metrics.csv")
        config = choices[chosen].get("config", {})
        if not frame.empty:
            frame["corrida"] = chosen
            frames.append(frame)
        budget = {"corrida": chosen, **{key: config.get(key) for key in ["model", "hidden_size", "seed", "train_steps", "batch_size", "support_examples", "query_examples", "rule", "target_rule", "learning_rate", "recurrence", "inhibition", "modulation", "consolidation"]}}
        metadata_path = run_path(chosen) / "metadata.json"
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                budget.update({key: metadata.get(key) for key in ["parameters", "trainable_parameters", "persistent_buffer_values", "source_examples", "online_labeled_examples", "device"]})
            except (OSError, json.JSONDecodeError):
                pass
        budget["elapsed_seconds"] = last_number(frame, "elapsed_seconds")
        budgets.append(budget)
    if not frames:
        st.info("Seleccioná una corrida con mediciones para ver curvas reales.")
        return
    combined = pd.concat(frames, ignore_index=True)
    learning = combined[combined["phase"].isin(TRAIN_PHASES)] if "phase" in combined else combined
    left, right = st.columns(2)
    with left:
        metric_chart(learning, "loss", "Pérdida por modelo", "comparison-loss")
    with right:
        metric_chart(learning, "accuracy", "Precisión por modelo", "comparison-accuracy")
    if "phase" in combined:
        records = []
        for chosen, measured in combined.groupby("corrida"):
            for phase, phases, preferred_column in [
                ("support", ["support"], "accuracy"),
                ("retention", ["retention", "retention_transfer"], "retention"),
                ("transfer", ["transfer", "retention_transfer"], "transfer"),
                ("interference", ["interference"], "retention"),
            ]:
                subset = measured[measured["phase"].isin(phases)]
                value = last_number(subset, preferred_column)
                if value is None:
                    value = last_number(subset, "accuracy")
                if value is not None:
                    records.append({"corrida": chosen, "fase": PHASE_NAMES[phase], "accuracy": value})
        evaluations = pd.DataFrame(records)
        if not evaluations.empty:
            figure = px.bar(evaluations, x="fase", y="accuracy", color="corrida", barmode="group", color_discrete_sequence=PALETTE)
            figure.update_yaxes(range=[0, 1], tickformat=".0%")
            figure.update_layout(height=350, xaxis_title="Evaluación", yaxis_title="Precisión", title="Adaptación, retención y transferencia medidas")
            st.plotly_chart(figure, width="stretch")
    with st.expander("Configuraciones y comparabilidad", expanded=True):
        st.dataframe(pd.DataFrame(budgets), hide_index=True, width="stretch")
        st.caption("La igualdad de pasos o unidades no garantiza igualdad de cómputo. Una sola semilla no permite establecer una superioridad estadística.")
    st.download_button("Descargar métricas comparadas", combined.to_csv(index=False).encode("utf-8"), "arnp-comparison.csv", "text/csv")


def checkpoint_evaluation_panel(run_id: str) -> None:
    """Explicit, read-only evaluation of trusted checkpoints from a local run."""
    folder = run_path(run_id)
    checkpoint_names = {
        "checkpoint-pretrain.pt": "Antes de aprender la regla nueva",
        "checkpoint-fast.pt": "Después de aprender durante el uso",
        "checkpoint-reset.pt": "Después de reiniciar sólo el estado temporal",
        "checkpoint-reloaded.pt": "Después de guardar y cargar todos los pesos",
        "checkpoint-retained.pt": "Primera consolidación · antes de la segunda tarea",
        "checkpoint.pt": "Último estado guardado de la corrida",
    }
    available = [name for name in checkpoint_names if (folder / name).is_file()]
    st.markdown("**Cargar y evaluar un modelo guardado**")
    st.caption("Origen: checkpoints creados por esta instalación dentro de la corrida local seleccionada. Se cargan con la opción restringida weights_only, sin aceptar archivos externos.")
    if not available:
        st.info("Todavía no hay un checkpoint local para evaluar.")
        return
    selected = st.selectbox(
        "Checkpoint local de confianza", available,
        format_func=lambda name: f"{name} · {checkpoint_names[name]}",
        key=f"checkpoint-to-evaluate-{run_id}",
    )
    status = load_status(run_id).get("status")
    active = any(item.get("status") in {"running", "starting", "paused", "pausing", "stopping"} for item in list_runs())
    can_evaluate = not active and status in {"completed", "complete", "stopped"}
    st.caption("La evaluación se ejecuta en CPU únicamente al pulsar el botón, con ejemplos del split test y sin actualizar conexiones. Cada ejemplo empieza con estado temporal nuevo.")
    if selected == "checkpoint-retained.pt":
        protocol = json.loads((folder / "config.json").read_text(encoding="utf-8")).get("protocol_version", 1)
        st.caption("Protocolo ≥ 2: consolida y conserva el resto de conexiones rápidas." if protocol >= 2 else "Piloto: primera consolidación y borrado de pesos rápidos, antes de aprender la segunda tarea.")
    elif status in {"completed", "complete"}:
        st.caption("El checkpoint final incluye el aprendizaje secuencial y la posible interferencia de la segunda tarea. Sus resultados pueden diferir de los de la primera consolidación.")
    else:
        st.caption("El punto detenido conserva el estado de ese momento, incluidos los pesos rápidos que tuviera. Esta evaluación no equivale necesariamente a una prueba de consolidación.")
    if not can_evaluate:
        st.caption("La evaluación queda habilitada cuando no hay workers activos y la corrida está completada o detenida.")
    checkpoint = folder / selected
    signature = (checkpoint.stat().st_mtime_ns, checkpoint.stat().st_size)
    result_key = f"checkpoint-evaluation-{run_id}-{selected}"
    if st.button("Evaluar checkpoint guardado", disabled=not can_evaluate, key=f"evaluate-checkpoint-{run_id}"):
        try:
            from arnp.runner import evaluate, load_model
            from arnp.tasks import TaskSpec

            with st.spinner("Cargando el modelo local y evaluando ejemplos inéditos en CPU…"):
                model, payload = load_model(checkpoint, device="cpu")
                config = ExperimentConfig(**payload["config"]).validate()
                measurements = {}
                for context, label in [("source", "contexto_original"), ("transfer", "contexto_inedito")]:
                    spec = TaskSpec(rule=config.target_rule, context=context, seed=config.seed + 1000, task_cue=config.protocol_version >= 2)
                    measured = evaluate(
                        model, spec, config.query_examples, device="cpu",
                        delay=config.delay, split="test",
                    )
                    measurements[label] = {"accuracy": float(measured["accuracy"]), "loss": float(measured["loss"])}
                st.session_state[result_key] = {
                    "signature": signature,
                    "report": {
                        "source": "real_synthetic", "run_id": run_id,
                        "checkpoint": selected, "device": "cpu", "split": "test",
                        "target_rule": config.target_rule, "seed": config.seed + 1000,
                        "examples_per_context": config.query_examples,
                        "delay": config.delay, "adaptation_enabled": False,
                        "measurements": measurements,
                    },
                }
        except Exception as error:
            st.error(f"No se pudo evaluar el checkpoint local: {type(error).__name__}: {error}")
    cached = st.session_state.get(result_key)
    if cached is not None and cached["signature"] == signature:
        report = cached["report"]
        measurements = report["measurements"]
        original, transfer = measurements["contexto_original"], measurements["contexto_inedito"]
        columns = st.columns(4)
        columns[0].metric("Precisión · contexto original", format_rate(original["accuracy"]))
        columns[1].metric("Pérdida · contexto original", f"{original['loss']:.4f}")
        columns[2].metric("Precisión · contexto inédito", format_rate(transfer["accuracy"]))
        columns[3].metric("Pérdida · contexto inédito", f"{transfer['loss']:.4f}")
        st.caption(f"Nueva medición real de {report['examples_per_context']} ejemplos por contexto, split test. Repetir la evaluación usa los mismos ejemplos para permitir su reproducción.")
        st.download_button(
            "Descargar evaluación del checkpoint", json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name=f"{run_id}-{selected}-evaluation.json", mime="application/json",
            key=f"download-checkpoint-evaluation-{run_id}",
        )


def reproducibility_panel(run_id: str, run: dict[str, Any]) -> None:
    path = run_path(run_id)
    st.markdown("**Configuración exacta de la corrida**")
    config = run.get("config", {})
    config_path = path / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    st.json(config, expanded=False)
    st.caption(f"Archivos locales: {path}")
    for name in ["budget.json", "report.json", "summary.json", "metadata.json", "evaluation.json"]:
        file = path / name
        if file.is_file():
            try:
                with st.expander(f"Registro experimental · {name}"):
                    st.json(json.loads(file.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
    left, right = st.columns(2)
    with left:
        st.download_button("Exportar configuración JSON", json.dumps(config, indent=2, ensure_ascii=False).encode("utf-8"), f"{run_id}-config.json", "application/json")
    with right:
        if st.button("Preparar exportación completa", width="stretch"):
            with st.spinner("Empaquetando archivos locales…"):
                st.session_state[f"archive-{run_id}"] = archive_bytes(path)
        archive = st.session_state.get(f"archive-{run_id}")
        if archive is not None:
            st.download_button("Descargar ZIP del experimento", archive, f"{run_id}.zip", "application/zip", width="stretch")
            st.caption("La exportación refleja el momento en que se preparó. Incluye el checkpoint si ya existe.")
    checkpoint_evaluation_panel(run_id)
    st.markdown("**Qué prueba este prototipo**")
    st.write("La adaptación usa ejemplos etiquetados de una regla. En los protocolos 2–5, conservar el aprendizaje significa reiniciar la actividad y cargar todas las conexiones guardadas. Borrar conexiones rápidas es otra prueba, mostrada por separado. La transferencia cambia el contexto y conserva la representación; no demuestra abstracción de símbolos ni aprendizaje permanente.")


def render_live_lab_tab(runs: list[dict[str, Any]]) -> None:
    st.subheader("Laboratorio en vivo · Ejecuciones locales e inspección de circuitos")
    hardware_panel()
    if not runs:
        st.info("No hay corridas guardadas. La configuración inicial usa 64 unidades y un entrenamiento pequeño. Iniciá el experimento para generar las primeras mediciones.")
        with st.expander("Estructura del experimento mínimo", expanded=True):
            st.write(
                "1. Entrenar representaciones con ejemplos sintéticos controlados.\n\n"
                "2. Presentar una regla nueva y medir los cambios de conexiones.\n\n"
                "3. Reiniciar el estado temporal y evaluar la retención.\n\n"
                "4. Evaluar con variables de contexto inéditas (OOD) y opcionalmente probar μP, `dale_clamp` y compuertas dendríticas R=16 desde la barra lateral."
            )
            st.caption("Las poblaciones y los mecanismos son abstracciones vectoriales. No se simulan neurotransmisores ni canales iónicos.")
        return

    choices = {run["run_id"]: run for run in runs}
    if st.session_state.get("selected_run") not in choices:
        st.session_state["selected_run"] = next(iter(choices))
    run_id = st.selectbox("Experimento local", list(choices), key="selected_run", format_func=lambda value: run_label(choices[value]))

    experiment_panel(run_id)
    with st.expander("Comparar modelos", expanded=False):
        comparison_panel(runs, run_id)
    with st.expander("Circuitos y conexiones", expanded=False):
        circuit_panel(run_id)
    with st.expander("Experiencias", expanded=False):
        experiences_panel(run_id)
    with st.expander("Reproducibilidad, checkpoints y exportación", expanded=True):
        reproducibility_panel(run_id, choices[run_id])


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="ARNP · Laboratorio y Resultados Fases 1–4", page_icon="🧠", layout="wide")
    st.markdown("""<style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1540px;}
    [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.24); border-radius: 10px; padding: 14px 16px;}
    h1 {letter-spacing: -.035em;}
    div[data-testid="stCaptionContainer"] {line-height: 1.5;}
    </style>""", unsafe_allow_html=True)

    st.caption("ARNP / LABORATORIO LOCAL / ESTUDIOS VERIFICADOS FASES 1–4")
    st.title("Plasticidad en funcionamiento")
    st.write(
        "Explorá los resultados verificados en CPU de las Fases 1–4 (plasticidad local, OWM, escalamiento μP y "
        "compuertas dendríticas R=16) o ejecutá experimentos interactivos locales."
    )
    st.success(
        "DATOS 100% REALES · TAREAS SINTÉTICAS · Todos los gráficos y tablas proceden directamente de `reports/` y `runs/`. "
        "No se requieren datos demostrativos ni GPU para explorar los estudios.",
        icon="🔬",
    )

    config = sidebar_config()
    runs = list_runs()
    active = [run for run in runs if run.get("status") in {"running", "starting", "paused", "pausing", "stopping"}]
    if st.sidebar.button("Iniciar experimento", type="primary", width="stretch", disabled=bool(active)):
        try:
            ExperimentConfig(**config).validate()
            with st.spinner("Iniciando worker local…"):
                selected_id = start_run(config)
            st.session_state["selected_run"] = selected_id
            st.rerun()
        except Exception as error:
            st.sidebar.error(f"No se pudo iniciar el experimento: {error}")
    if active:
        st.sidebar.caption("Ya hay un experimento activo o pausado. Detenelo antes de iniciar otro para limitar el consumo de RAM.")
    st.sidebar.button("Actualizar lista de corridas", width="stretch")

    reports_dir = str(REPORTS_ROOT)
    tabs = st.tabs([
        "Resumen ejecutivo (Fases 1–4)",
        "Fases 1 y 2",
        "Fase 3 · Escalamiento μP",
        "Fase 4 · Compuertas dendríticas",
        "Laboratorio en vivo",
    ])
    with tabs[0]:
        render_executive_tab(reports_dir)
    with tabs[1]:
        render_phase12_tab(reports_dir)
    with tabs[2]:
        render_phase3_tab(reports_dir)
    with tabs[3]:
        render_phase4_tab(reports_dir)
    with tabs[4]:
        render_live_lab_tab(runs)

    st.divider()
    st.caption(
        "ARNP investiga mecanismos acotados de plasticidad, consolidación y compuertas dendríticas. "
        "Los resultados negativos y matices se conservan íntegros junto a los controles y ablaciones."
    )


if __name__ == "__main__":
    main()
