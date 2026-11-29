"""Bounded approved study: nine validation-only tuning runs + thirty final runs.

Run from the project root: .venv\Scripts\python scripts/run_phase1_study.py
Never changes the historical pilot. Completed runs require matching provenance.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.config import ExperimentConfig
from arnp.control import RUNS_ROOT, atomic_json, list_runs, read_json, worker_lock
from arnp.runner import run_experiment
from arnp.study_runner import PROTOCOL, code_hash

FINAL_SEEDS = [101, 211, 307, 401, 503]
DEV_SEED = 909
REPORT = ROOT / "reports" / "phase1_study"


def conditions(base):
    return {"arnp_full": base,
            "arnp_head": replace(base, recurrent_plasticity=False),
            "head_sgd": replace(base, model="head_sgd", recurrent_plasticity=False),
            "frozen": replace(base, model="frozen"),
            "gru34": replace(base, model="sgd", hidden_size=34),
            "gru60": replace(base, model="sgd", hidden_size=60)}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        from arnp.study_reporting import generate
        print(generate(RUNS_ROOT, REPORT))
        return
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": PROTOCOL, "code_sha256": code_hash(), "device": args.device,
                "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "development_seed": DEV_SEED, "final_seeds": FINAL_SEEDS,
                "max_runs": 39, "offline_batches": 80, "batch_size": 32,
                "target_support": 64, "next_task_support": 64, "query_count": 256,
                "local_head_rates": [.03, .12, .48], "gru_rates": [.003, .03, .12],
                "selection": "Largest target validation accuracy after 64 supports; ties choose smaller rate. No test split used in development.",
                "learning_threshold": "Validation >80% at three consecutive checks (every eight supports); count at confirmation.",
                "scope": "Cued bit0 -> bit1 -> bit0. Transfer changes nuisance coordinates only. No architecture scaling.",
                "primary_contrasts": ["full minus head-only local", "head-only local minus ordinary head SGD", "full minus GRU34", "full minus GRU60"]}
    path = REPORT / "manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise RuntimeError("Cambió el protocolo/código: no se pueden mezclar resultados. Usá otra versión de estudio.")
    atomic_json(path, manifest)
    base = ExperimentConfig(protocol_version=2, hidden_size=64, train_steps=80, batch_size=32,
                            support_examples=64, query_examples=256, device=args.device)
    def run(label, cfg):
        folder = RUNS_ROOT / f"phase1v2-{cfg.study_role}-{label}-s{cfg.seed}"
        old = read_json(folder / "summary.json")
        if old:
            if read_json(folder / "config.json") != cfg.to_dict() or read_json(folder / "metadata.json").get("code_sha256") != manifest["code_sha256"]:
                raise RuntimeError(f"Procedencia incompatible en {folder.name}")
            print(f"Ya completada: {folder.name}", flush=True)
            return old
        print(f"Ejecutando {folder.name} (h={cfg.hidden_size}, online_lr={cfg.online_learning_rate})", flush=True)
        atomic_json(folder / "command.json", {"action": "run"})
        result = run_experiment(cfg, folder, resume=(folder / "checkpoint.pt").exists())
        if read_json(folder / "status.json").get("status") != "completed":
            print("Estudio detenido por comando. Volvé a ejecutar este script para continuar.", flush=True)
            raise SystemExit(0)
        print(f"Resultado real: nueva regla={result['retention']:.3f}, contexto nuevo={result['transfer']:.3f}", flush=True)
        return result
    with worker_lock():
        if any(r.get("status") in {"starting", "running", "paused", "pausing", "stopping"} for r in list_runs()):
            raise RuntimeError("Ya existe un worker activo")
        scores = []
        selected = {}
        dev = replace(base, seed=DEV_SEED, study_role="development")
        for family, rates in [("arnp_full", manifest["local_head_rates"]),
                              ("gru34", manifest["gru_rates"]), ("gru60", manifest["gru_rates"])]:
            candidates = []
            for rate in rates:
                cfg = conditions(dev)[family]
                cfg = replace(cfg, plastic_lr=rate if family == "arnp_full" else cfg.plastic_lr,
                              online_learning_rate=rate)
                measured = run(f"{family}-lr{rate}", cfg)
                score = measured["after_support"]["target"]["accuracy"]
                scores.append({"family": family, "rate": rate, "validation_accuracy": score})
                candidates.append((score, -rate))
            selected[family] = -max(candidates)[1]
        atomic_json(REPORT / "tuning.json", {"selection_locked_before_final_runs": True,
                    "development_seed": DEV_SEED, "scores": scores, "selected": selected})
        for seed in FINAL_SEEDS:
            for label, cfg in conditions(replace(base, seed=seed, study_role="final")).items():
                rate = selected.get(label, selected["arnp_full"])
                run(label, replace(cfg, plastic_lr=selected["arnp_full"], online_learning_rate=rate))
    from arnp.study_reporting import generate
    print(generate(RUNS_ROOT, REPORT), flush=True)


if __name__ == "__main__":
    main()
