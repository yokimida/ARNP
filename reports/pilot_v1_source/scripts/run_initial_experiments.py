r"""Reproduce the initial small experiment suite without downloading any models.

Run with .venv\Scripts\python.exe scripts\run_initial_experiments.py.
Each training subprocess exits before the next starts to limit peak RAM.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from arnp.cli import matched_gru_size  # noqa: E402
from arnp.config import ExperimentConfig  # noqa: E402
from arnp.control import RUNS_ROOT, atomic_json, list_runs, read_json  # noqa: E402


def arguments():
    parser = argparse.ArgumentParser(description="Pruebas y experimentos iniciales ARNP")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    return parser.parse_args()


def source_fingerprint():
    paths = [PROJECT_ROOT / "app.py", PROJECT_ROOT / "pyproject.toml"]
    for directory in ("src", "tests", "scripts"):
        paths.extend((PROJECT_ROOT / directory).rglob("*.py"))
    hashes = {path.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(set(paths)) if path.is_file()}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": hashes}


def command(*parts, capture=False, cpu_only=False):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[variable] = "2"
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if cpu_only:
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
    print("\n> " + subprocess.list2cmdline([sys.executable, *map(str, parts)]), flush=True)
    result = subprocess.run([sys.executable, *map(str, parts)], cwd=PROJECT_ROOT,
                            env=environment, check=True, text=True, encoding="utf-8",
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout if capture else None


def experiment_plan(args):
    gru_size = matched_gru_size(args.hidden_size**2 + 15 * args.hidden_size + 2)
    plan = []
    for seed in args.seeds:
        base = ExperimentConfig(train_steps=args.steps, hidden_size=args.hidden_size,
                                seed=seed, device=args.device).validate()
        conditions = [("plastic", base), ("frozen", replace(base, model="frozen")),
                      ("gru", replace(base, model="gru", hidden_size=gru_size)),
                      ("sgd", replace(base, model="sgd", hidden_size=gru_size))]
        conditions += [(f"no_{flag}", replace(base, **{flag: False}))
                       for flag in ("recurrence", "inhibition", "modulation", "consolidation")]
        for label, configuration in conditions:
            name = f"suite-{label}-h{configuration.hidden_size}-s{seed}-n{args.steps}"
            plan.append((name, configuration, "suite"))
    delayed = ExperimentConfig(train_steps=args.steps, hidden_size=args.hidden_size,
                               seed=args.seeds[0], device=args.device, delay=4).validate()
    for label, configuration in [
        ("plastic", delayed),
        ("gru", replace(delayed, model="gru", hidden_size=gru_size)),
        ("no_recurrence", replace(delayed, recurrence=False)),
    ]:
        name = f"delay4-{label}-h{configuration.hidden_size}-s{configuration.seed}-n{args.steps}"
        plan.append((name, configuration, "delay"))
    return plan


def prepare_run(name, configuration, fingerprint):
    folder = RUNS_ROOT / name
    previous_configuration = read_json(folder / "config.json")
    previous_source = read_json(folder / "protocol_source.json")
    if previous_configuration and previous_configuration != asdict(configuration):
        raise RuntimeError(f"Configuracion previa diferente en {folder}. Conserve esa corrida en otra carpeta antes de repetir.")
    if (folder / "summary.json").exists() or (folder / "checkpoint.pt").exists():
        if previous_source.get("sha256") != fingerprint["sha256"]:
            raise RuntimeError(f"No se reutiliza {folder}: el codigo registrado difiere o no tiene procedencia. Conserve esa corrida en otra carpeta.")
    atomic_json(folder / "config.json", asdict(configuration))
    atomic_json(folder / "protocol_source.json", fingerprint)


def main():
    args = arguments()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Las semillas deben ser distintas")
    active = [run["run_id"] for run in list_runs()
              if run.get("status") in {"starting", "running", "paused", "pausing", "stopping"}]
    if active:
        raise RuntimeError("Detenga los experimentos activos antes de ejecutar la suite: " + ", ".join(active))
    plan = experiment_plan(args)
    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    command("-m", "pytest", "-q", "--tb=short", "--basetemp", PROJECT_ROOT / ".pytest_workspace_initial",
            "--junitxml", reports / "pytest.xml", cpu_only=True)
    doctor = command("-m", "arnp.cli", "doctor", capture=True)
    print(doctor, flush=True)
    (reports / "environment.json").write_text(doctor, encoding="utf-8")
    freeze = command("-m", "pip", "freeze", capture=True)
    packages = [line for line in freeze.splitlines()
                if line and not line.startswith(("-e", "#")) and not line.lower().startswith("arnp")]
    (PROJECT_ROOT / "requirements-lock-cuda.txt").write_text(
        "# Entorno Windows/Python 3.12 medido. CPU: usar install_windows.ps1 -Device Cpu.\n"
        "--extra-index-url https://download.pytorch.org/whl/cu128\n" + "\n".join(packages) + "\n", encoding="utf-8")
    fingerprint = source_fingerprint()
    for name, configuration, _ in plan:
        prepare_run(name, configuration, fingerprint)
    atomic_json(reports / "reproducibility_manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "source": "real_synthetic",
        "python": sys.version, "platform": platform.platform(), "source_fingerprint": fingerprint,
        "runs": [{"run_id": name, "config": asdict(cfg), "group": group} for name, cfg, group in plan],
        "scalability": {"sizes": [64, 96, 128], "steps": 5, "device": args.device},
    })
    print(f"Se ejecutaran {len(plan)} corridas pequenas secuenciales; sin modelos externos.", flush=True)
    command("-m", "arnp.cli", "suite", "--seeds", *args.seeds, "--steps", args.steps,
            "--hidden-size", args.hidden_size, "--device", args.device)
    for name, _, group in plan:
        if group != "delay":
            continue
        folder = RUNS_ROOT / name
        if (folder / "summary.json").exists():
            print(f"Completada previamente: {name}", flush=True)
            continue
        atomic_json(folder / "command.json", {"action": "run"})
        options = ["-m", "arnp.cli", "worker", "--run-id", name]
        if (folder / "checkpoint.pt").exists():
            options.append("--resume")
        command(*options)
    command("-m", "arnp.cli", "scalability", "--sizes", 64, 96, 128, "--steps", 5,
            "--device", args.device)
    command("-m", "arnp.cli", "report", "--root", "runs", "--output", "reports")
    print("Finalizado: informes en reports/ y checkpoints completos en runs/.", flush=True)


if __name__ == "__main__":
    main()
