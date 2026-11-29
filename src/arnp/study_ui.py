"""Readable protocol-2 panels. This module never imports PyTorch."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from .control import PROJECT_ROOT, read_json, run_path

NAMES = {"baseline": "Antes de aprender", "after_support": "Después de ejemplos",
         "reset": "Reiniciar actividad", "reload": "Guardar y cargar",
         "consolidate": "Consolidar sin borrar", "final": "Después de otra regla"}
CONDITIONS = {"arnp_full": "ARNP completo", "arnp_head": "ARNP: sólo salida plástica",
              "head_sgd": "Misma salida con SGD", "frozen": "ARNP sin aprendizaje durante el uso",
              "gru34": "GRU 34", "gru60": "GRU 60"}


def read_frame(path):
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def rate(value):
    return "Sin medición" if value is None else f"{value:.1%}"


def live(folder, status, controls):
    cfg, summary, meta = (read_json(folder / f"{name}.json") for name in ("config", "summary", "metadata"))
    st.markdown("**Protocolo 2 · mediciones reales de tareas sintéticas**")
    st.write("1. Entrenamiento convencional → 2. Aprender con ejemplos durante el uso → 3. Reiniciar actividad → 4. Guardar y cargar → 5. Consolidar → 6. Recordar reglas anteriores → 7. Probar contexto desconocido → 8. Comparar modelos.")
    if cfg.get("study_role") == "development":
        st.warning("Desarrollo: sólo validación para elegir la tasa. Esta corrida no es un resultado final.")
    st.caption(f"Estado: {status.get('status', 'pendiente')} · dispositivo del worker: {status.get('device', meta.get('device', 'por comprobar'))}")
    if status.get("error"):
        st.error(status["error"])
    controls(folder.name, status)
    total = status.get("total_steps", 1)
    st.progress(min(status.get("step", 0) / max(1, total), 1.0))
    st.caption("Cada ejemplo comienza con actividad y memoria temporal nuevas. Las conexiones aprendidas se conservan. La prueba de reinicio verifica esta separación; no mide memoria de un flujo temporal continuo.")
    frame = read_frame(folder / "metrics.csv")
    if frame.empty:
        st.info("Todavía no hay mediciones. Un indicador vacío significa que la prueba no se ejecutó.")
        return
    endpoint = frame[frame.phase.isin(NAMES)]
    columns = st.columns(4)
    columns[0].metric("Última precisión medida", rate(float(frame.iloc[-1].accuracy)))
    for column, phase, title, key in [(columns[1], "reload", "Conservado al cargar", "accuracy"),
                                     (columns[2], "after_support", "Contexto desconocido", "transfer")]:
        values = endpoint[endpoint.phase == phase]
        column.metric(title, rate(float(values.iloc[-1][key])) if not values.empty else "Sin medición")
    latest = frame.iloc[-1]
    columns[3].metric("Cambios durante el uso", str(int(latest.online_updates)))
    st.caption(f"La última precisión corresponde a {latest.phase}, conjunto {latest.split}. La transferencia mantiene las coordenadas que representan los bits y cambia sólo el contexto.")
    for phase, label in [("pretrain", "Entrenamiento convencional · train"),
                         ("support", "Aprender la regla nueva · validación"),
                         ("sequential", "Aprender otra regla · validación")]:
        data = frame[frame.phase == phase]
        if not data.empty:
            x = "step" if phase == "pretrain" else "experiences"
            fig = px.line(data, x=x, y="accuracy", markers=True, title=label)
            fig.update_yaxes(range=[0, 1], tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True, key=f"v2-{folder.name}-{phase}")
    if not endpoint.empty:
        display = endpoint[["phase", "split", "accuracy", "source_accuracy", "transfer"]].rename(columns={"phase": "Prueba", "accuracy": "Regla nueva", "source_accuracy": "Regla anterior", "transfer": "Contexto nuevo", "split": "Datos"})
        display["Prueba"] = display["Prueba"].map(NAMES)
        st.dataframe(display, hide_index=True, use_container_width=True)
    fields = ["fast_norm", "consolidated_norm", "parameter_delta_norm", "recurrent_fast_norm", "readout_fast_norm"]
    changes = frame[["step"] + fields].melt("step", var_name="Medida", value_name="Cambio").dropna()
    if not changes.empty:
        st.plotly_chart(px.line(changes, x="step", y="Cambio", color="Medida", title="Conexiones: magnitud de los cambios medidos"), use_container_width=True)
    st.caption("Cambios rápidos: conexiones locales guardadas. Consolidados: la fracción copiada a otro almacén. Parámetros: cambios convencionales desde el final del entrenamiento inicial. Incluyen sesgos y usan la misma norma. Vacío = mecanismo no aplicable; cero = medido sin cambio.")
    branches = summary.get("consolidation_erase_branches")
    if branches:
        with st.expander("Prueba separada: qué ocurre al borrar conexiones rápidas"):
            st.write("Se clona el mismo modelo aprendido. Se copia 0%, 50% o 100% de sus cambios y después se borra el resto. Copiar todo es una comprobación de guardado; no demuestra resistencia al olvido.")
            st.dataframe(pd.DataFrame(branches).T.rename_axis("Fracción copiada"))
    st.caption(meta.get("activity_scope", ""))
    st.download_button("Descargar mediciones del protocolo 2", frame.to_csv(index=False), file_name=f"{folder.name}-metrics.csv")


def compare(runs, selected):
    st.markdown("**Comparación de la Fase 1**")
    st.write("Seis condiciones, cinco semillas finales distintas de la usada para elegir las tasas. Las tareas y oportunidades de aprendizaje coinciden; se muestran las diferencias de almacenamiento y tiempo.")
    report = PROJECT_ROOT / "reports" / "phase1_study"
    frame = read_frame(report / "summary.csv")
    if frame.empty:
        st.info("Todavía no se publicó un estudio final completo. Las corridas de desarrollo y las manuales se mantienen separadas.")
    else:
        st.caption(f"Resultados reales: {len(frame)} corridas finales. Cada punto corresponde a una semilla.")
        fields = {"retention": "Precisión al cargar todos los pesos", "transfer": "Precisión en contexto nuevo", "target_forgetting": "Pérdida de la regla nueva después de otra regla", "adaptation_gain": "Mejora por ejemplos nuevos"}
        metric = st.selectbox("Qué comparar", list(fields), format_func=fields.get)
        frame["Modelo"] = frame.condition.map(CONDITIONS)
        st.plotly_chart(px.strip(frame, x="Modelo", y=metric, color="Modelo", hover_data=["seed"], title=fields[metric]), use_container_width=True)
        st.dataframe(frame.groupby("Modelo")[[metric]].agg(["mean", "std", "min", "max", "count"]), use_container_width=True)
        st.dataframe(frame[["Modelo", "seed", "parameters", "total_learned_values", "training_seconds", "online_seconds", "elapsed_seconds", "peak_rss_mb", "peak_vram_allocated_mb", "experiences_to_80_three_checks"]], hide_index=True, use_container_width=True)
        st.caption("Umbral: superar 80% de validación en tres controles consecutivos, separados por ocho experiencias. Vacío = no alcanzado. El pico de RAM se muestrea entre episodios; VRAM de PyTorch excluye parte del controlador. Cinco semillas no justifican una conclusión general de superioridad.")
        st.download_button("Exportar resultados finales por semilla", frame.to_csv(index=False), "phase1-results.csv")
        curves = read_frame(report / "curves.csv")
        if not curves.empty:
            subset = curves[curves.phase == "support"].copy()
            subset["Modelo"] = subset.condition.map(CONDITIONS)
            fig = px.line(subset, x="experiences", y="accuracy", color="Modelo", line_group="seed", hover_data=["seed"], title="Adquisición durante el uso · validación · cada línea es una semilla")
            fig.update_yaxes(range=[0, 1], tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)
    st.info("La transferencia de este estudio cambia variables de contexto y conserva la representación. Todavía no se evaluó generalización de principios a símbolos nuevos. El piloto histórico usa otro protocolo y no se mezcla aquí.")
