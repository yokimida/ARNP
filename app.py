"""Local Streamlit laboratory for ARNP.

Run with ``streamlit run app.py`` from the project directory. All displayed
measurements come from files written by an actual local experiment worker.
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
PALETTE = ["#36c4b4", "#fbaf66", "#99a8fb", "#ed7eaa", "#74b3e8"]
TRAIN_PHASES = ["train", "training", "pretrain"]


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
    return f"{run['run_id']} · {model} · {config.get('hidden_size', '?')} unidades"


def format_rate(value: Any) -> str:
    try:
        return f"{float(value):.1%}" if np.isfinite(float(value)) else "—"
    except (TypeError, ValueError):
        return "—"


def last_number(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame:
        return None
    numbers = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(numbers.iloc[-1]) if not numbers.empty else None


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
    st.plotly_chart(figure, use_container_width=True, key=key)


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
    st.plotly_chart(figure, use_container_width=True, key=key)


def sidebar_config() -> dict[str, Any]:
    st.sidebar.markdown("### Configurar experimento")
    st.sidebar.caption("Protocolo 2: identifica la regla, conserva todos los pesos al reiniciar y separa la prueba de borrado.")
    model = st.sidebar.selectbox("Modelo", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    hidden_size = st.sidebar.select_slider(
        "Unidades recurrentes", options=[32, 34, 60, 64, 96, 128], value=64,
        help="Empezá con 64–128. Un tamaño mayor no implica una mejor hipótesis.",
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
        plastic_lr = st.number_input("Tasa de plasticidad local", 0.001, 1.0, 0.12, 0.01, format="%.3f")
        online_lr = st.number_input("Tasa convencional durante el uso", 0.001, 1.0, 0.12, 0.01, format="%.3f")
        consolidation_rate = st.slider("Fracción de consolidación", 0.0, 1.0, 0.5, 0.05)
        checkpoint_every = st.number_input("Guardar cada N pasos", 1, 100, 10)
    with st.sidebar.expander("Ablaciones de mecanismos"):
        st.caption("Aplican a ARNP. Cambiá un mecanismo por vez y mantené semilla y presupuesto.")
        recurrence = st.checkbox("Recurrencia", value=True)
        inhibition = st.checkbox("Inhibición selectiva", value=True)
        modulation = st.checkbox("Modulación de plasticidad", value=True)
        consolidation = st.checkbox("Consolidación", value=True)
        recurrent_plasticity = st.checkbox("Permitir cambios plásticos recurrentes", value=True)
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
        protocol_version=2, recurrent_plasticity=recurrent_plasticity,
        online_learning_rate=float(online_lr),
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
        columns[3].caption("El worker comprueba PyTorch y CUDA al iniciar. Detectar una GPU aquí no confirma CUDA.")
    st.caption("RAM y VRAM son mediciones del sistema y del dispositivo completo; incluyen otros programas.")


def controls(run_id: str, status: dict[str, Any]) -> None:
    current = status.get("status", "pending")
    columns = st.columns(3)
    if columns[0].button("Pausar", disabled=current not in {"running", "starting"}, use_container_width=True):
        try:
            command_run(run_id, "pause")
            st.toast("Pausa solicitada; se guarda el estado al llegar a un punto seguro.")
            st.rerun()
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))
    resumable = current in {"paused", "stopped", "interrupted", "failed", "error"}
    if columns[1].button("Reanudar / cargar punto guardado", disabled=not resumable, use_container_width=True):
        try:
            command_run(run_id, "resume")
            st.toast("Reanudación solicitada desde el punto guardado local.")
            st.rerun()
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))
    if columns[2].button("Detener y guardar", disabled=current not in {"running", "starting", "paused"}, use_container_width=True):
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
    if config.get("protocol_version", 1) == 2:
        from arnp.study_ui import live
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
            st.dataframe(evaluated[visible], use_container_width=True, hide_index=True)
    if "fast_norm" in frame or "consolidated_norm" in frame:
        columns_to_show = [name for name in ["step", "fast_norm", "consolidated_norm"] if name in frame]
        plastic = frame[columns_to_show].melt(id_vars="step", var_name="Componente", value_name="Norma")
        figure = px.line(plastic, x="step", y="Norma", color="Componente", color_discrete_sequence=PALETTE, markers=True)
        figure.update_layout(title="Magnitud de los cambios en conexiones", height=280, margin=dict(l=12, r=12, t=45, b=12))
        st.plotly_chart(figure, use_container_width=True, key=f"norms-{run_id}")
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
    if config.get("protocol_version", 1) == 2:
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
            st.plotly_chart(figure, use_container_width=True, key=f"populations-{run_id}")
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
    st.dataframe(frame, use_container_width=True, hide_index=True, height=430)
    st.download_button("Descargar experiencias CSV", frame.to_csv(index=False).encode("utf-8"), file_name=f"{run_id}-experiences.csv", mime="text/csv", key=f"download-experiences-{run_id}")


def comparison_panel(runs: list[dict[str, Any]], run_id: str) -> None:
    current = next(r for r in runs if r["run_id"] == run_id)
    protocol = current.get("config", {}).get("protocol_version", 1)
    if protocol == 2:
        from arnp.study_ui import compare
        compare(runs, run_id)
        return
    runs = [r for r in runs if r.get("config", {}).get("protocol_version", 1) == protocol]
    st.caption("Sólo piloto histórico. Las barras de adaptación usan validación; retención y transferencia usan test y no son directamente el mismo conjunto.")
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
            st.plotly_chart(figure, use_container_width=True)
    with st.expander("Configuraciones y comparabilidad", expanded=True):
        st.dataframe(pd.DataFrame(budgets), hide_index=True, use_container_width=True)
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
        st.caption("Protocolo 2: consolida y conserva el resto de conexiones rápidas." if protocol == 2 else "Piloto: primera consolidación y borrado de pesos rápidos, antes de aprender la segunda tarea.")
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
                    spec = TaskSpec(rule=config.target_rule, context=context, seed=config.seed + 1000, task_cue=config.protocol_version == 2)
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
    st.json(config, expanded=True)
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
        if st.button("Preparar exportación completa", use_container_width=True):
            with st.spinner("Empaquetando archivos locales…"):
                st.session_state[f"archive-{run_id}"] = archive_bytes(path)
        archive = st.session_state.get(f"archive-{run_id}")
        if archive is not None:
            st.download_button("Descargar ZIP del experimento", archive, f"{run_id}.zip", "application/zip", use_container_width=True)
            st.caption("La exportación refleja el momento en que se preparó. Incluye el checkpoint si ya existe.")
    checkpoint_evaluation_panel(run_id)
    st.markdown("**Qué prueba este prototipo**")
    st.write("La adaptación usa ejemplos etiquetados de una regla. En el protocolo 2, conservar el aprendizaje significa reiniciar la actividad y cargar todas las conexiones guardadas. Borrar conexiones rápidas es otra prueba, mostrada por separado. En el piloto anterior ambas pruebas estaban mezcladas. La transferencia cambia el contexto y conserva la representación; no demuestra abstracción de símbolos ni aprendizaje permanente.")
    st.write("Los checkpoints son artefactos locales de confianza e incluyen estados de aprendizaje. Podés cargarlos para evaluar con el botón anterior, o continuar una corrida detenida mediante Reanudar. La interfaz no acepta archivos de modelo de terceros.")


def main() -> None:
    st.set_page_config(page_title="ARNP · Laboratorio experimental", page_icon="🧠", layout="wide")
    st.markdown("""<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1540px;}
    [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22); border-radius: 10px; padding: 14px 16px;}
    h1 {letter-spacing: -.035em;} div[data-testid="stCaptionContainer"] {line-height: 1.5;}
    </style>""", unsafe_allow_html=True)
    st.caption("ARNP / LABORATORIO LOCAL / PROTOTIPO EXPERIMENTAL")
    st.title("Plasticidad en funcionamiento")
    st.write("Medí cómo cambian las conexiones, qué se conserva al reiniciar la actividad y qué se transfiere a contextos inéditos.")
    st.success("EJECUCIONES REALES · TAREAS SINTÉTICAS · El panel muestra mediciones de experimentos locales. No se muestran datos demostrativos.", icon="🔬")
    hardware_panel()
    config = sidebar_config()
    runs = list_runs()
    active = [run for run in runs if run.get("status") in {"running", "starting", "paused", "pausing", "stopping"}]
    if st.sidebar.button("Iniciar experimento", type="primary", use_container_width=True, disabled=bool(active)):
        try:
            with st.spinner("Iniciando worker local…"):
                selected_id = start_run(config)
            st.session_state["selected_run"] = selected_id
            st.rerun()
        except Exception as error:
            st.sidebar.error(f"No se pudo iniciar el experimento: {error}")
    if active:
        st.sidebar.caption("Ya hay un experimento activo o pausado. Detenelo antes de iniciar otro para limitar el consumo de RAM.")
    st.sidebar.button("Actualizar lista de corridas", use_container_width=True)
    if not runs:
        st.info("No hay corridas guardadas. La configuración inicial usa 64 unidades y un entrenamiento pequeño. Iniciá el experimento para generar las primeras mediciones.")
        with st.expander("Estructura del experimento mínimo", expanded=True):
            st.write("1. Entrenar representaciones con ejemplos sintéticos controlados.\n\n2. Presentar una regla y medir los cambios de conexiones.\n\n3. Reiniciar el estado temporal y evaluar la retención.\n\n4. Evaluar el principio con variables de contexto inéditas, conservando las coordenadas semánticas.")
            st.caption("Las poblaciones y los mecanismos son abstracciones vectoriales. No se simulan neurotransmisores ni canales iónicos.")
        return
    choices = {run["run_id"]: run for run in runs}
    if st.session_state.get("selected_run") not in choices:
        st.session_state["selected_run"] = next(iter(choices))
    run_id = st.selectbox("Experimento local", list(choices), key="selected_run", format_func=lambda value: run_label(choices[value]))
    tabs = st.tabs(["Experimento en vivo", "Comparar modelos", "Circuitos y conexiones", "Experiencias", "Reproducibilidad y exportación"])
    with tabs[0]:
        experiment_panel(run_id)
    with tabs[1]:
        comparison_panel(runs, run_id)
    with tabs[2]:
        circuit_panel(run_id)
    with tabs[3]:
        experiences_panel(run_id)
    with tabs[4]:
        reproducibility_panel(run_id, choices[run_id])
    st.divider()
    st.caption("ARNP investiga mecanismos acotados de plasticidad y consolidación. Los resultados negativos se conservan y deben interpretarse junto con los controles y las ablaciones.")


if __name__ == "__main__":
    main()
