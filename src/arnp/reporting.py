"""Exporta resultados reales existentes; no genera curvas demostrativas."""
from pathlib import Path
import json

import pandas as pd
import plotly.express as px


def collect_results(root):
    rows = []
    for path in sorted(Path(root).glob("*/summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        if config.get("protocol_version", 1) != 1:
            continue  # Protocol 2 has its own report and explicit comparisons.
        row.update(run_id=path.parent.name, recurrence=config["recurrence"], inhibition=config["inhibition"],
                   modulation=config["modulation"], consolidation_enabled=config["consolidation"], delay=config["delay"],
                   source_rule=config["rule"], target_rule=config["target_rule"])
        rows.append(row)
    return pd.DataFrame(rows)


def generate_report(root="runs", output="reports"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = collect_results(root)
    if df.empty:
        raise ValueError("No hay experimentos reales completos para informar")
    df.to_csv(output / "summary.csv", index=False)
    curves = []
    for row in df.itertuples():
        frame = pd.read_csv(Path(root) / row.run_id / "metrics.csv")
        frame["run_id"] = row.run_id
        curves.append(frame)
    all_curves = pd.concat(curves, ignore_index=True)
    fig = px.line(all_curves, x="step", y="accuracy", color="run_id", line_dash="phase",
                  labels={"step": "Paso del protocolo", "accuracy": "Precisión (fracción)", "run_id": "Corrida", "phase": "Fase"},
                  title="ARNP · curvas experimentales reales · datos sintéticos controlados")
    fig.update_yaxes(range=[0, 1])
    fig.write_html(output / "curves.html", include_plotlyjs=True)
    configs = [json.loads((Path(root) / r.run_id / "config.json").read_text()) for r in df.itertuples()]
    budgets = {(c["train_steps"], c["batch_size"], c["support_examples"], c["query_examples"], c["learning_rate"], c["plastic_lr"]) for c in configs}
    if len(budgets) != 1:
        raise ValueError("El informe del piloto no puede agrupar presupuestos o tasas diferentes")
    sections = ["# ARNP — informe del protocolo histórico 1", "",
                "Advertencia de auditoría: la retención histórica incluye borrar conexiones rápidas; no es sólo reiniciar actividad. "
                "Los ceros fast_norm del modelo SGD no miden sus cambios convencionales. Consultar reports/audit_phase1/INFORME.md.", "",
                "Fuente: corridas locales completas sobre datos sintéticos; no hay métricas demostrativas. "
                "El conjunto es un estudio piloto, no una evaluación de inteligencia general.", "",
                "## Protocolo", "",
                f"Preentrenamiento supervisado de {df.iloc[0].source_rule}; adaptación con etiquetas de {df.iloc[0].target_rule} en soporte disjunto; "
                "evaluación sin actualizaciones, consolidación, borrado de conexiones rápidas y de todo estado temporal. "
                "Transferencia a entradas inéditas de otro contexto y después aprendizaje secuencial de bit0 para medir interferencia. "
                "Cada entrada se presenta tres pasos, seguida del retraso configurado. "
                "Las curvas de soporte usan la partición validation; los resultados finales usan test, independiente de soporte y monitorización. "
                "No se ajustaron hiperparámetros usando los resultados de evaluación.", "",
                "## Resultados por condición", ""]
    for row in df.itertuples():
        sections.append(f"- `{row.run_id}`: modelo {row.model}, semilla {row.seed}, {row.hidden_size} unidades, "
                        f"{row.parameters} parámetros. Precisión de nueva regla: {row.target_before:.3f} → "
                        f"{row.target_after_fast:.3f}; tras consolidar y borrar memoria rápida: {row.retention:.3f}. "
                        f"Transferencia: {row.transfer:.3f}; retención después de interferencia: "
                        f"{row.retention_after_interference:.3f}. Tiempo: {row.elapsed_seconds:.2f} s; "
                        f"VRAM máxima asignada por PyTorch: {row.peak_vram_allocated_mb:.1f} MiB.")
    group = df.groupby(["model", "recurrence", "inhibition", "modulation", "consolidation_enabled", "hidden_size", "delay", "source_rule", "target_rule"])[["adaptation_gain", "retention", "transfer", "forgetting"]].agg(["mean", "std", "count"])
    group.to_csv(output / "aggregate.csv")
    sections.extend(["", "## Límites e interpretación", "",
        "La transferencia conserva las cuatro coordenadas semánticas canónicas y cambia variables de contexto irrelevantes. "
        "No demuestra descubrir símbolos ni transferir representaciones desconocidas. En bit0/bit1 el azar nominal es 50%; "
        "las proporciones empíricas de clase pueden variar. En AND el predictor mayoritario ronda 75%.", "",
        "La consolidación copia una fracción de las conexiones rápidas a buffers persistentes. "
        "Guardar un cambio no prueba que sea útil: se informa por separado la precisión retenida. "
        "La regla local de salida recibe error supervisado; la recurrente usa trazas pre/post y confianza moduladora. "
        "Este protocolo no identifica por sí solo cuánto aprendizaje corresponde a cada matriz.", "",
        "La comparación iguala ejemplos, pasos de preentrenamiento y oportunidades de soporte. "
        "La suite ajusta el tamaño GRU para aproximar el número de parámetros entrenables del modelo plástico; "
        "no iguala FLOPs ni todas las memorias auxiliares. metadata.json registra parámetros, buffers y presupuesto. "
        "La GRU fija no actualiza sus parámetros en soporte: el comparador SGD sí. "
        "Las tasas locales y por gradiente son diferentes y no fueron optimizadas en una búsqueda comparable. "
        "Por ello no se concluye superioridad entre arquitecturas.", "",
        "Las ablaciones son diagnósticos preliminares con variación de inicialización/topología. "
        "La ablación sin modulación usa una puerta abierta y reemplaza la confianza recurrente por uno. "
        "Se retira esa señal de desempeño; con feedback siempre autorizado no se evalúa la selección entre etiquetas válidas e inválidas. "
        "Las pruebas unitarias comprueban el bloqueo con puerta cero.", "",
        "## Resultados negativos y próximas hipótesis", "",
        "Las corridas donde no mejora la nueva regla o cae la retención se conservan en summary.csv. "
        "No se descartan semillas desfavorables. Medir ganancias en más semillas y con un conjunto final sellado; "
        "separar plasticidad recurrente y de lectura; someter la puerta a feedback distractor; "
        "probar remapeo semántico aprendido, retrasos más largos y protección selectiva contra interferencia.", "",
        "## Artefactos verificables", "",
        "summary.csv contiene cada resultado; aggregate.csv incluye media, desviación muestral y cantidad. "
        "curves.html contiene curvas interactivas completas y funciona sin conexión. "
        "Cada corrida conserva configuración, métricas, ejemplos de evaluación, instantáneas, entorno y SHA-256 de checkpoint. "
        "El checkpoint final corresponde al final secuencial; evaluation.json conserva la evaluación de la primera consolidación.", ""])
    (output / "initial_report.md").write_text("\n".join(sections), encoding="utf-8")
    return output / "initial_report.md"
