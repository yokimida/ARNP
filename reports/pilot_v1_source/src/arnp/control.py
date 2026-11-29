"""Control local por archivos atómicos; un único worker evita competir por RAM."""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from datetime import datetime, timezone

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = PROJECT_ROOT / "runs"


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def run_path(run_id):
    if Path(run_id).name != run_id or not run_id or run_id in {".", ".."}:
        raise ValueError("Identificador inválido")
    return RUNS_ROOT / run_id


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default if default is not None else {}


def load_status(run_id):
    status = read_json(run_path(run_id) / "status.json")
    if status.get("status") in {"running", "pausing", "paused", "stopping", "starting"}:
        pid = status.get("pid")
        if pid and not psutil.pid_exists(pid):
            status["status"] = "interrupted"
    return status


def list_runs():
    if not RUNS_ROOT.exists():
        return []
    return [dict(read_json(p / "config.json"), run_id=p.name,
                 config=read_json(p / "config.json"), **load_status(p.name))
            for p in sorted(RUNS_ROOT.iterdir(), reverse=True) if p.is_dir() and (p / "config.json").exists()]


def _launch(run_id, resume=False):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    args = [sys.executable, "-m", "arnp.cli", "worker", "--run-id", run_id]
    if resume:
        args.append("--resume")
    folder = run_path(run_id)
    with (folder / "worker.log").open("a", encoding="utf-8") as log:
        proc = subprocess.Popen(args, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    atomic_json(folder / "status.json", {"status": "starting", "pid": proc.pid, "step": 0})


def start_run(config):
    from .config import ExperimentConfig
    cfg = ExperimentConfig(**config).validate()
    if any(r.get("status") in {"starting", "running", "paused", "pausing", "stopping"} for r in list_runs()):
        raise RuntimeError("Ya hay un experimento activo. Detenelo antes de iniciar otro.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    folder = run_path(run_id)
    atomic_json(folder / "config.json", cfg.to_dict())
    atomic_json(folder / "command.json", {"action": "run"})
    _launch(run_id)
    return run_id


def command_run(run_id, action):
    folder = run_path(run_id)
    if action not in {"pause", "resume", "stop"} or not (folder / "config.json").exists():
        raise ValueError("Comando o experimento inválido")
    status = load_status(run_id).get("status")
    if action == "resume" and status in {"stopped", "interrupted", "failed"}:
        if not (folder / "checkpoint.pt").exists():
            raise ValueError("No hay un checkpoint para reanudar")
        if any(r["run_id"] != run_id and r.get("status") in {"running", "starting", "paused", "pausing", "stopping"} for r in list_runs()):
            raise RuntimeError("Hay otro worker activo")
        atomic_json(folder / "command.json", {"action": "run"})
        _launch(run_id, resume=True)
    else:
        atomic_json(folder / "command.json", {"action": {"resume": "run"}.get(action, action)})


def resource_status():
    import torch
    mem = psutil.virtual_memory()
    data = {"cpu_ram_used_gb": mem.used / 1024**3, "cpu_ram_percent": mem.percent,
            "cuda_available": torch.cuda.is_available(), "gpu_name": None,
            "vram_used_mb": None, "vram_total_mb": None,
            "process_ram_mb": psutil.Process().memory_info().rss / 1024**2}
    if data["cuda_available"]:
        data["gpu_name"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        data.update(vram_used_mb=(total - free) / 1024**2, vram_total_mb=total / 1024**2)
    return data
