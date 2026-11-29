"""Control local por archivos atómicos; un único worker evita competir por RAM."""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager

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
    if status.get("status") == "starting" and not status.get("pid"):
        status.update(read_json(run_path(run_id) / "worker_identity.json"))
    if status.get("status") in {"running", "pausing", "paused", "stopping", "starting"}:
        pid = status.get("pid")
        alive = bool(pid and psutil.pid_exists(pid))
        if alive and status.get("process_created"):
            try:
                alive = abs(psutil.Process(pid).create_time() - status["process_created"]) < 0.01
            except psutil.Error:
                alive = False
        if pid and not alive:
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
    try:
        atomic_json(folder / "status.json", {"status": "starting", "step": 0})
        with (folder / "worker.log").open("a", encoding="utf-8") as log:
            proc = subprocess.Popen(args, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        atomic_json(folder / "worker_identity.json", {"pid": proc.pid,
                    "process_created": psutil.Process(proc.pid).create_time()})
    except Exception as exc:
        atomic_json(folder / "status.json", {"status": "failed", "error": str(exc)})
        raise


@contextmanager
def worker_lock():
    """Atomic launch/study lock with process identity and stale-owner recovery."""
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    path = RUNS_ROOT / ".worker.lock"
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            owner = read_json(path)
            try:
                live = abs(psutil.Process(owner["pid"]).create_time() - owner["created"]) < .01
            except (psutil.Error, KeyError):
                live = not owner
            if live or attempt:
                raise RuntimeError("Hay otro worker o estudio activo")
            path.unlink(missing_ok=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump({"pid": os.getpid(), "created": psutil.Process().create_time()}, out)
        yield
    finally:
        path.unlink(missing_ok=True)


def resource_guard(min_available_mb=256, device=None):
    available = psutil.virtual_memory().available / 1024**2
    if available < min_available_mb:
        raise RuntimeError(f"RAM disponible {available:.0f} MiB; se requieren {min_available_mb} MiB de margen. Cerrá aplicaciones y reanudá.")
    if device == "cuda":
        import torch
        free, _ = torch.cuda.mem_get_info()
        if free < 128 * 1024**2:
            raise RuntimeError("VRAM libre inferior al margen de 128 MiB")


def _start_run_locked(config):
    from .config import ExperimentConfig
    cfg = ExperimentConfig(**config).validate()
    resource_guard()
    if any(r.get("status") in {"starting", "running", "paused", "pausing", "stopping"} for r in list_runs()):
        raise RuntimeError("Ya hay un experimento activo. Detenelo antes de iniciar otro.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    folder = run_path(run_id)
    atomic_json(folder / "config.json", cfg.to_dict())
    atomic_json(folder / "command.json", {"action": "run"})
    _launch(run_id)
    return run_id


def start_run(config):
    with worker_lock():
        return _start_run_locked(config)


def _command_run_locked(run_id, action):
    folder = run_path(run_id)
    if action not in {"pause", "resume", "stop"} or not (folder / "config.json").exists():
        raise ValueError("Comando o experimento inválido")
    status = load_status(run_id).get("status")
    if action == "resume" and status in {"stopped", "interrupted", "failed"}:
        resource_guard()
        if not (folder / "checkpoint.pt").exists():
            raise ValueError("No hay un checkpoint para reanudar")
        if any(r["run_id"] != run_id and r.get("status") in {"running", "starting", "paused", "pausing", "stopping"} for r in list_runs()):
            raise RuntimeError("Hay otro worker activo")
        atomic_json(folder / "command.json", {"action": "run"})
        _launch(run_id, resume=True)
    else:
        atomic_json(folder / "command.json", {"action": {"resume": "run"}.get(action, action)})


def command_run(run_id, action):
    if action == "resume" and load_status(run_id).get("status") in {"stopped", "interrupted", "failed"}:
        with worker_lock():
            return _command_run_locked(run_id, action)
    return _command_run_locked(run_id, action)


def resource_status(lightweight=False):
    mem = psutil.virtual_memory()
    data = {"cpu_ram_used_gb": mem.used / 1024**3, "cpu_ram_percent": mem.percent,
            "cuda_available": None, "gpu_name": None,
            "vram_used_mb": None, "vram_total_mb": None,
            "process_ram_mb": psutil.Process().memory_info().rss / 1024**2}
    if lightweight:
        try:
            output = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                        text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            name, used, total = output.splitlines()[0].rsplit(",", 2)
            data.update(gpu_name=name.strip(), vram_used_mb=float(used), vram_total_mb=float(total))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
        return data
    import torch
    data["cuda_available"] = torch.cuda.is_available()
    if data["cuda_available"]:
        data["gpu_name"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        data.update(vram_used_mb=(total - free) / 1024**2, vram_total_mb=total / 1024**2)
    return data
