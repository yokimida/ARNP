"""Experimentos breves, evaluación sin adaptación y checkpoints reanudables."""
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import platform
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from .config import ExperimentConfig
from .control import atomic_json, read_json, resource_status
from .models import ModelConfig, build_model
from .tasks import TaskSpec, batch_for_spec, rule_input_dim


METRIC_FIELDS = ["step", "phase", "loss", "accuracy", "retention", "transfer", "fast_norm",
                 "consolidated_norm", "elapsed_seconds", "model"]
EXPERIENCE_FIELDS = ["step", "phase", "index", "target", "prediction", "correct", "plastic_delta",
                     "bit0", "bit1", "modulator", "update_kind", "input_json"]


def select_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se pidió CUDA pero PyTorch no puede utilizarla; ejecutá doctor")
    return "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"


def model_config(config):
    return ModelConfig(kind=config.model, input_dim=rule_input_dim(config.rule),
                       hidden_size=config.hidden_size,
                       learning_rate=config.learning_rate, plastic_lr=config.plastic_lr,
                       consolidation_rate=config.consolidation_rate, recurrence=config.recurrence,
                       inhibition=config.inhibition, modulation=config.modulation,
                       consolidation=config.consolidation, seed=config.seed,
                       recurrent_plasticity=config.recurrent_plasticity,
                       recurrent_rule=config.recurrent_rule, recurrent_lr=config.recurrent_lr,
                       input_plasticity=config.input_plasticity, input_lr=config.input_lr,
                       pre_ema_decay=config.pre_ema_decay, owm_gamma=config.owm_gamma,
                       owm_in_gamma=config.owm_in_gamma,
                       width_scaling=config.width_scaling,
                       ei_balanced_timescales=config.ei_balanced_timescales,
                       dale_clamp=config.dale_clamp,
                       dendritic_gating=config.dendritic_gating,
                       dendritic_gate_rank=config.dendritic_gate_rank,
                       online_credit=config.online_credit,
                       gate_plasticity=config.gate_plasticity,
                       gate_lr=config.gate_lr)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)


def present(model, x, delay=0):
    """Presenta entradas estáticas [B, D] (3 + delay ticks) o secuencias [B, T, D]."""
    state = model.initial_state(x.shape[0])
    activities = []
    if x.ndim == 3:
        for tick in range(x.shape[1]):
            current = x[:, tick]
            pre_state = state
            logits, state = model(current, state)
            if "h" in state:
                activities.append(state["h"].detach().mean(0).cpu().numpy())
        return logits, state, pre_state, current, activities
    for tick in range(3 + delay):
        current = x if tick < 3 else torch.zeros_like(x)
        pre_state = state
        logits, state = model(current, state)
        if "h" in state:
            activities.append(state["h"].detach().mean(0).cpu().numpy())
    return logits, state, pre_state, current, activities


def tensors(spec, n, split, offset, device):
    x, y = batch_for_spec(spec, n, split=split, offset=offset)
    return torch.as_tensor(x, dtype=torch.float32, device=device), torch.as_tensor(y, dtype=torch.long, device=device)


def evaluate(model, spec, count, device, delay=0, split="query"):
    """No observa etiquetas hasta terminar la predicción y no altera pesos."""
    was_training = model.training
    model.eval()
    correct, total_loss, activities, records = 0, 0.0, [], []
    with torch.no_grad():
        for offset in range(0, count, 64):
            x, y = tensors(spec, min(64, count - offset), split, offset, device)
            logits, _, _, _, trace = present(model, x, delay)
            preds = logits.argmax(-1)
            correct += (preds == y).sum().item()
            total_loss += F.cross_entropy(logits, y, reduction="sum").item()
            activities = trace
            records.extend({"index": offset + i, "target": int(t), "prediction": int(p), "correct": int(t == p)}
                           for i, (t, p) in enumerate(zip(y.cpu().tolist(), preds.cpu().tolist())))
    model.train(was_training)
    return {"accuracy": correct / count, "loss": total_loss / count, "activity": np.array(activities).T,
            "records": records}


def _append_csv(path, row, fields):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _trim_csv(path, next_index):
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        fields = reader.fieldnames
        rows = [r for r in reader if int(r.get("step", -1)) < next_index]
    with path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(folder, model, optimizer, config, next_index, elapsed, summary, state=None):
    checkpoint = {"format_version": 1, "config": asdict(config), "model": model.state_dict(),
                  "optimizer": optimizer.state_dict(), "next_index": next_index, "elapsed": elapsed,
                  "summary": summary, "rng_cpu": torch.get_rng_state(),
                  "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                  "temporal_state": {k: v.detach().cpu() for k, v in (state or {}).items()}}
    temp = folder / "checkpoint.tmp"
    torch.save(checkpoint, temp)
    os.replace(temp, folder / "checkpoint.pt")


def load_model(path, device="cpu"):
    """Sólo archivos locales confiables; carga restringida weights_only."""
    payload = torch.load(path, map_location=device, weights_only=True)
    cfg = ExperimentConfig(**payload["config"]).validate()
    model = build_model(model_config(cfg), device)
    model.load_state_dict(payload["model"])
    return model, payload


def run_experiment(config, folder, resume=False):
    if config.protocol_version == 2:
        from .study_runner import run_v2
        return run_v2(config, folder, resume)
    if config.protocol_version == 3:
        from .study_runner import run_v3
        return run_v3(config, folder, resume)
    if config.protocol_version == 4:
        from .study_runner import run_v4
        return run_v4(config, folder, resume)
    if config.protocol_version == 5:
        from .study_runner import run_v5
        return run_v5(config, folder, resume)
    config.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if resume:
        saved_config = read_json(folder / "config.json")
        if ExperimentConfig(**saved_config).to_dict() != asdict(config):
            raise ValueError("Para reanudar debe coincidir exactamente la configuración guardada")
    atomic_json(folder / "config.json", asdict(config))
    device = select_device(config.device)
    # CUDA BLAS determinism setting precedes the first matrix multiply.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(config.seed)
    model = build_model(model_config(config), device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    total = config.train_steps + 2 * config.support_examples + 2
    next_index, elapsed_base, summary = 0, 0.0, {}
    if resume:
        model, payload = load_model(folder / "checkpoint.pt", device)
        if ExperimentConfig(**payload["config"]).to_dict() != asdict(config):
            raise ValueError("La configuración del checkpoint no coincide con la corrida")
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        optimizer.load_state_dict(payload["optimizer"])
        next_index, elapsed_base, summary = payload["next_index"], payload["elapsed"], payload["summary"]
        torch.set_rng_state(payload["rng_cpu"].cpu())
        if device == "cuda" and payload["rng_cuda"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in payload["rng_cuda"]])
        for name in ["metrics.csv", "experiences.csv"]:
            _trim_csv(folder / name, next_index)
    specs = {"source": TaskSpec(rule=config.rule, context="source", seed=config.seed),
             "target": TaskSpec(rule=config.target_rule, context="source", seed=config.seed + 1000),
             "transfer": TaskSpec(rule=config.target_rule, context="transfer", seed=config.seed + 1000)}
    started = time.monotonic()
    initial_resources = resource_status()
    meta = {"source": "real_synthetic", "created_utc": datetime.now(timezone.utc).isoformat(),
            "torch": torch.__version__, "numpy": np.__version__, "device": device,
            "python": platform.python_version(), "platform": platform.platform(),
            "implementation_sha256": hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes()
                       for n in ["models.py", "tasks.py", "runner.py", "config.py"])).hexdigest(),
            "hardware": initial_resources, "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "persistent_buffer_values": sum(b.numel() for b in model.buffers()),
            "source_examples": config.train_steps * config.batch_size,
            "online_labeled_examples": 2 * config.support_examples,
            "cue_steps": 3, "delay_steps": config.delay,
            "transfer_scope": "New nuisance context; canonical semantic feature coordinates are preserved.",
            "budget_note": "Equal examples, source optimizer steps and support opportunities; parameter counts and algorithmic costs differ. GRU is frozen during support; SGD baseline updates conventionally."}
    atomic_json(folder / "metadata.json", meta)
    activity = np.empty((config.hidden_size, 0))
    last_state = None

    def status(value, step, **kwargs):
        atomic_json(folder / "status.json", {"status": value, "step": step, "total_steps": total,
                    "pid": os.getpid(), "device": device, **kwargs})

    def snapshot(label=None):
        snap = {k: np.asarray(v) for k, v in model.snapshot().items() if not isinstance(v, dict)}
        snap["activity"] = activity
        filename = f"snapshot-{label}.npz" if label else "snapshot.npz"
        temp = folder / (filename + ".tmp.npz")
        np.savez_compressed(temp, **snap)
        os.replace(temp, folder / filename)

    def checkpoint(index):
        save_checkpoint(folder, model, optimizer, config, index,
                        elapsed_base + time.monotonic() - started, summary, last_state)
        snapshot()

    def query(name, split="test"):
        return evaluate(model, specs[name], config.query_examples, device, config.delay, split)

    def metric(step, phase, loss, accuracy, retention=None, transfer=None):
        snap = model.snapshot()
        fast = float(np.sqrt(sum(float(np.square(v).sum()) for k, v in snap.items() if "fast" in k)))
        consolidated = float(np.sqrt(sum(float(np.square(v).sum()) for k, v in snap.items() if "consolidated" in k)))
        _append_csv(folder / "metrics.csv", {"step": step, "phase": phase, "loss": loss,
                     "accuracy": accuracy, "retention": retention, "transfer": transfer,
                     "fast_norm": fast, "consolidated_norm": consolidated,
                     "elapsed_seconds": elapsed_base + time.monotonic() - started, "model": config.model}, METRIC_FIELDS)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    status("running", next_index)
    try:
        for index in range(next_index, total):
            action = read_json(folder / "command.json", {"action": "run"}).get("action")
            if action == "stop":
                checkpoint(index)
                status("stopped", index)
                return summary
            if action == "pause":
                checkpoint(index)
                status("paused", index)
                while action == "pause":
                    time.sleep(0.25)
                    action = read_json(folder / "command.json").get("action")
                if action == "stop":
                    checkpoint(index)
                    status("stopped", index)
                    return summary
                status("running", index)
            model.train()
            if index < config.train_steps:
                x, y = tensors(specs["source"], config.batch_size, "train", index * config.batch_size, device)
                optimizer.zero_grad(set_to_none=True)
                logits, last_state, _, _, trace = present(model, x, config.delay)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                activity = np.array(trace).T
                metric(index, "pretrain", loss.item(), (logits.argmax(-1) == y).float().mean().item())
                if index == config.train_steps - 1:
                    summary["source_before"] = query("source")["accuracy"]
                    summary["target_before"] = query("target")["accuracy"]
                    summary["transfer_before"] = query("transfer")["accuracy"]
                    snapshot("pretrain")
            elif index < config.train_steps + config.support_examples:
                support_index = index - config.train_steps
                x, y = tensors(specs["target"], 1, "support", support_index, device)
                with torch.no_grad():
                    logits, last_state, pre_state, current, trace = present(model, x, config.delay)
                update = model.adapt(current, y, pre_state, modulator=1.0)
                activity = np.array(trace).T
                pred = int(logits.argmax(-1).item())
                _append_csv(folder / "experiences.csv", {"step": index, "phase": "support", "index": support_index,
                            "target": y.item(), "prediction": pred, "correct": int(pred == y.item()),
                            "plastic_delta": update.get("update_norm", 0.0), "bit0": int(x[0, 0] > 0),
                            "bit1": int(x[0, 1] > 0), "modulator": 1.0,
                            "update_kind": {"plastic": "local", "sgd": "gradient"}.get(config.model, "none"),
                            "input_json": json.dumps(x[0].cpu().tolist())}, EXPERIENCE_FIELDS)
                q = query("target", "validation")
                metric(index, "support", q["loss"], q["accuracy"])
            elif index == config.train_steps + config.support_examples:
                summary["target_after_fast"] = query("target")["accuracy"]
                summary["source_after_fast"] = query("source")["accuracy"]
                summary["fast_norm_before_consolidation"] = sum(float(np.linalg.norm(v)) for k, v in model.snapshot().items() if "fast" in k)
                summary["recurrent_fast_norm_before_consolidation"] = float(np.linalg.norm(model.snapshot()["recurrent_fast"]))
                snapshot("fast")
                summary["consolidation"] = model.consolidate()
                model.reset_fast()
                q, transfer = query("target"), query("transfer")
                activity = q["activity"]
                summary.update(retention=q["accuracy"], transfer=transfer["accuracy"],
                               source_after_consolidation=query("source")["accuracy"])
                snapshot("retained")
                metric(index, "retention_transfer", q["loss"], q["accuracy"], q["accuracy"], transfer["accuracy"])
                atomic_json(folder / "evaluation.json", {"source": "real_synthetic", "retention": q["records"],
                             "transfer": transfer["records"]})
                checkpoint(index + 1)
                shutil.copyfile(folder / "checkpoint.pt", folder / "checkpoint-retained.pt")
            elif index < total - 1:
                # Second online task reuses the original rule with new independent support examples.
                j = index - config.train_steps - config.support_examples - 1
                sequential_spec = TaskSpec(rule=config.rule, context="source", seed=config.seed + 2000)
                x, y = tensors(sequential_spec, 1, "support", j, device)
                with torch.no_grad():
                    logits, last_state, pre_state, current, trace = present(model, x, config.delay)
                update = model.adapt(current, y, pre_state, modulator=1.0)
                activity = np.array(trace).T
                pred = int(logits.argmax(-1).item())
                _append_csv(folder / "experiences.csv", {"step": index, "phase": "sequential", "index": j,
                            "target": y.item(), "prediction": pred, "correct": int(pred == y.item()),
                            "plastic_delta": update.get("update_norm", 0.0), "bit0": int(x[0, 0] > 0),
                            "bit1": int(x[0, 1] > 0), "modulator": 1.0,
                            "update_kind": {"plastic": "local", "sgd": "gradient"}.get(config.model, "none"),
                            "input_json": json.dumps(x[0].cpu().tolist())}, EXPERIENCE_FIELDS)
                q, old = query("source", "validation"), query("target", "validation")
                metric(index, "sequential", q["loss"], q["accuracy"], old["accuracy"])
            else:
                model.consolidate()
                model.reset_fast()
                old, new = query("target"), query("source")
                summary.update(retention_after_interference=old["accuracy"], sequential_new_accuracy=new["accuracy"],
                               forgetting=summary["retention"] - old["accuracy"],
                               adaptation_gain=summary["target_after_fast"] - summary["target_before"],
                               transfer_gain=summary["transfer"] - summary["transfer_before"])
                metric(index, "interference", old["loss"], old["accuracy"], old["accuracy"])
            if (index + 1) % config.checkpoint_every == 0 or index == total - 1:
                checkpoint(index + 1)
            status("running", index + 1)
        elapsed = elapsed_base + time.monotonic() - started
        summary.update(elapsed_seconds=elapsed, source="real_synthetic", model=config.model, seed=config.seed,
                       hidden_size=config.hidden_size, device=device,
                       parameters=meta["parameters"], process_ram_end_mb=__import__("psutil").Process().memory_info().rss / 1024**2,
                       peak_vram_allocated_mb=torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0)
        summary["checkpoint_sha256"] = hashlib.sha256((folder / "checkpoint.pt").read_bytes()).hexdigest()
        atomic_json(folder / "summary.json", summary)
        status("completed", total)
        return summary
    except Exception as exc:
        status("failed", index if "index" in locals() else next_index, error=f"{type(exc).__name__}: {exc}")
        raise
