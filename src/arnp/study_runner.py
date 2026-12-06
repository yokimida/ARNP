"""Protocol 2: cued tasks, explicit persistence tests and recoverable journals.

One atomic checkpoint commits model, optimizer, cursor AND all measurement rows.
CSV/JSON are projections of that checkpoint, regenerated after interruption.
Each example is an episode (three cue frames plus optional blank frames).
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from torch import Tensor
from torch.nn import functional as F

from .config import ExperimentConfig
from .control import atomic_json, read_json, resource_guard, resource_status
from .models import NeuroplasticNetwork, build_model
from .runner import evaluate, model_config, present, seed_everything, select_device, tensors
from .tasks import TaskSpec

PROTOCOL = "arnp-phase1-v2"
PROTOCOL_V3 = "arnp-phase2-v1"


def code_hash():
    files = sorted(Path(__file__).parent.glob("*.py"))
    return hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in files)).hexdigest()


def specs_for(cfg):
    return {"source": TaskSpec(cfg.rule, "source", delay=cfg.delay, seed=cfg.seed, task_cue=True),
            "target": TaskSpec(cfg.target_rule, "source", delay=cfg.delay, seed=cfg.seed + 1000, task_cue=True),
            "transfer": TaskSpec(cfg.target_rule, "transfer", delay=cfg.delay, seed=cfg.seed + 1000, task_cue=True)}


@torch.no_grad()
def normalize_input_columns_(model, target_norm: float):
    """Enforce uniform column L2 norms on input weights equally for ARNP and GRU."""
    if isinstance(model, NeuroplasticNetwork):
        w = model.input_projection.weight
        norms = w.norm(dim=0, keepdim=True).clamp(min=1e-8)
        w.mul_(target_norm / norms)
    else:
        h = model.config.hidden_size
        w = model.cell.weight_ih
        for gate in range(3):
            block = w[gate * h : (gate + 1) * h]
            norms = block.norm(dim=0, keepdim=True).clamp(min=1e-8)
            block.mul_(target_norm / norms)


@torch.no_grad()
def initial_input_column_norm(model) -> float:
    if isinstance(model, NeuroplasticNetwork):
        return float(model.input_projection.weight.norm(dim=0).mean().item())
    h = model.config.hidden_size
    return float(model.cell.weight_ih[:h].norm(dim=0).mean().item())


def joint_norm(values):
    return math.sqrt(sum(float(v.detach().square().sum()) for v in values))


def connection_metrics(model, reference):
    """Changes since end of offline training; biases count as connections."""
    delta = {n: p.detach() - reference[n].to(p.device) for n, p in model.named_parameters()}
    is_local = isinstance(model, NeuroplasticNetwork)
    result = {"parameter_delta_norm": joint_norm(delta.values()),
              "recurrent_parameter_delta_norm": joint_norm(v for n, v in delta.items() if n.startswith(("cell.", "recurrent_raw"))),
              "readout_parameter_delta_norm": joint_norm(v for n, v in delta.items() if n.startswith("readout.")),
              "fast_norm": None, "consolidated_norm": None,
              "recurrent_fast_norm": None, "readout_fast_norm": None,
              "online_updates": int(model.plastic_updates) if is_local else int(model.online_updates)}
    if is_local and model.config.kind in {"plastic", "frozen"}:
        result.update(fast_norm=joint_norm([model.recurrent_fast, model.readout_fast, model.bias_fast,
                                            model.input_fast, model.input_bias_fast]),
                      consolidated_norm=joint_norm([model.recurrent_consolidated, model.readout_consolidated,
                                                    model.bias_consolidated, model.input_consolidated,
                                                    model.input_bias_consolidated]),
                      recurrent_fast_norm=joint_norm([model.recurrent_fast]),
                      readout_fast_norm=joint_norm([model.readout_fast, model.bias_fast]),
                      input_fast_norm=joint_norm([model.input_fast, model.input_bias_fast]))
    return result


def online_update(model, x, y, cfg):
    """Local feedback or ordinary SGD; GRU differentiates the full episode."""
    with torch.no_grad():
        before, state, previous, frame, trace = present(model, x, cfg.delay)
    if cfg.model == "plastic":
        update = model.adapt(frame, y, previous)
        if cfg.owm_gamma > 0 and cfg.input_plasticity and x.ndim == 3 and x.shape[1] > 1:
            # Also record cue/distractor frames so OWM input projector protects all episode frames.
            model.observe_owm(x_in=x[:, :-1])
    elif cfg.model in {"head_sgd", "sgd"}:
        with torch.enable_grad():
            if cfg.model == "head_sgd":
                # Same fixed features, same CE objective and same step size as
                # local readout learning. Deliberately a numerical equivalence control.
                logits = F.linear(state["h"].detach(), model.readout.weight, model.readout.bias)
                params = (model.readout.weight, model.readout.bias)
            else:
                logits, _, _, _, _ = present(model, x, cfg.delay)
                params = tuple(model.parameters())
            loss = F.cross_entropy(logits, y)
            gradients = torch.autograd.grad(loss, params)
        with torch.no_grad():
            if cfg.model == "head_sgd" and cfg.owm_gamma > 0:
                gw, gb = model.project_readout_update(gradients[0], gradients[1])
                gradients = (gw, gb)
            changes = [g * cfg.online_learning_rate for g in gradients]
            for p, d in zip(params, changes):
                p.sub_(d)
            if cfg.model == "head_sgd":
                if cfg.owm_gamma > 0:
                    model.observe_owm(h_out=state["h"].detach())
                model.plastic_updates.add_(1)
            else:
                model.online_updates.add_(1)
        update = {"update_norm": joint_norm(changes)}
    else:
        update = {"update_norm": 0.0}
    return before, trace, update


def _project(folder, journal):
    """Recoverable, atomic materialized views; the checkpoint is authoritative."""
    import csv
    for name in ("metrics", "experiences"):
        rows = journal[name]
        if rows:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            tmp = folder / f"{name}.csv.tmp"
            with tmp.open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(tmp, folder / f"{name}.csv")
    atomic_json(folder / "evaluation.json", journal["evaluations"])


def run_v2(cfg, folder, resume=False):
    cfg.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"pid": os.getpid(), "process_created": psutil.Process().create_time()}
    cursor = 0
    actions = (["pretrain"] * cfg.train_steps + ["baseline"] + ["support"] * cfg.support_examples
               + ["after_support", "reset", "reload", "branches", "consolidate"]
               + ["sequential"] * cfg.support_examples + ["final"])
    def status(value, **extra):
        atomic_json(folder / "status.json", {**identity, "status": value, "step": cursor,
                    "total_steps": len(actions), **extra})
    status("starting")
    try:
        resource_guard(min_available_mb=128)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = select_device(cfg.device)
        seed_everything(cfg.seed)
        model = build_model(model_config(cfg), device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        journal = {"metrics": [], "experiences": [], "evaluations": {}}
        summary = {"source": "real_synthetic", "protocol": PROTOCOL, "model": cfg.model,
                   "seed": cfg.seed, "hidden_size": cfg.hidden_size, "study_role": cfg.study_role}
        reference = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        totals = {"training_seconds": 0.0, "online_seconds": 0.0, "evaluation_seconds": 0.0,
                  "io_seconds": 0.0, "paused_seconds": 0.0, "effective_forward_steps": 0,
                  "peak_rss_mb": psutil.Process().memory_info().rss / 1024**2}
        elapsed_base = 0.0
        activity = np.empty((cfg.hidden_size, 0), dtype=np.float32)
        if resume:
            payload = torch.load(folder / "checkpoint.pt", map_location=device, weights_only=True)
            if payload["config"] != asdict(cfg) or payload["code_hash"] != code_hash():
                raise ValueError("La configuración o el código cambió; creá otra corrida")
            model.load_state_dict(payload["model"])
            optimizer.load_state_dict(payload["optimizer"])
            cursor, journal, summary = payload["next_index"], payload["journal"], payload["summary"]
            reference, totals, elapsed_base = payload["reference"], payload["totals"], payload["elapsed"]
            activity = np.asarray(payload["activity"], dtype=np.float32)
            torch.set_rng_state(payload["rng_cpu"].cpu())
            if device == "cuda" and payload["rng_cuda"]:
                torch.cuda.set_rng_state_all([s.cpu() for s in payload["rng_cuda"]])
            _project(folder, journal)
        else:
            if (folder / "checkpoint.pt").exists():
                raise ValueError("Ya existe un checkpoint: usá reanudar o una carpeta nueva")
            atomic_json(folder / "config.json", asdict(cfg))
        specs = specs_for(cfg)
        split = "validation" if cfg.study_role == "development" else "test"
        meta = {"source": "real_synthetic", "protocol": PROTOCOL, "code_sha256": code_hash(),
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "learned_buffer_values": sum(b.numel() for n, b in model.named_buffers()
                    if cfg.model == "plastic" and n.endswith(("_fast", "_consolidated"))
                    and (cfg.recurrent_plasticity or not n.startswith("recurrent_"))
                    and (cfg.input_plasticity or not n.startswith("input_"))),
                "persistent_buffer_values": sum(b.numel() for b in model.buffers()),
                "source_examples": cfg.train_steps * cfg.batch_size,
                "online_labeled_examples": 2 * cfg.support_examples, "cue_steps": 3,
                "delay_steps": cfg.delay, "query_split": split, "device": device,
                "torch": str(torch.__version__), "numpy": np.__version__, "hardware": resource_status(),
                "transfer_scope": "Disjoint nuisance context; semantic coordinates and task cue unchanged; no symbol abstraction test.",
                "budget_note": "Same examples/opportunities. GRU SGD backpropagates full episode. Readout SGD and local head share fixed features/rate. Learned storage and measured time differ.",
                "temporal_state": "Reset for EVERY example; checkpoints occur only between episodes.",
                "activity_scope": "Mean over last evaluated batch, per tick; not population history across training."}
        meta["total_learned_values"] = meta["parameters"] + meta["learned_buffer_values"]
        atomic_json(folder / "metadata.json", meta)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        def sync():
            if device == "cuda":
                torch.cuda.synchronize()
        @contextmanager
        def timed(key):
            sync()
            start = time.perf_counter()
            yield
            sync()
            totals[key] += time.perf_counter() - start
        def snap(label=None):
            values = {k: np.asarray(v) for k, v in model.snapshot().items() if not isinstance(v, dict)}
            values.update(activity=activity, activity_step=np.asarray(cursor),
                          activity_phase=np.asarray(actions[max(0, cursor - 1)]),
                          activity_scope=np.asarray(meta["activity_scope"]))
            name = "snapshot" + (f"-{label}" if label else "") + ".npz"
            temp = folder / (name + ".tmp.npz")
            np.savez_compressed(temp, **values)
            os.replace(temp, folder / name)
        def commit(label=None):
            with timed("io_seconds"):
                payload = {"format_version": 2, "config": asdict(cfg), "code_hash": code_hash(),
                           "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "next_index": cursor, "summary": summary, "journal": journal,
                           "reference": reference, "totals": totals,
                           "elapsed": elapsed_base + time.perf_counter() - started,
                           "rng_cpu": torch.get_rng_state(),
                           "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                           "activity": activity.tolist(), "temporal_state": {}}
                temp = folder / "checkpoint.tmp"
                torch.save(payload, temp)
                os.replace(temp, folder / "checkpoint.pt")
                if label:
                    import shutil
                    shutil.copyfile(folder / "checkpoint.pt", folder / f"checkpoint-{label}.pt")
                _project(folder, journal)
                snap(label)
                if label:
                    snap()
        def query(name, query_split=split, current_model=None):
            nonlocal activity
            with timed("evaluation_seconds"):
                q = evaluate(current_model or model, specs[name], cfg.query_examples, device, cfg.delay, query_split)
            activity = q["activity"]
            return q
        def row(phase, q, **extra):
            changes = connection_metrics(model, reference)
            if phase == "pretrain":
                for key in ("parameter_delta_norm", "recurrent_parameter_delta_norm", "readout_parameter_delta_norm"):
                    changes[key] = None
            journal["metrics"].append({"step": cursor, "phase": phase, "model": cfg.model,
                "loss": q["loss"], "accuracy": q["accuracy"], "split": extra.pop("split", split),
                "elapsed_seconds": elapsed_base + time.perf_counter() - started,
                **changes, **extra})
        def endpoint(phase):
            measurements = {}
            for name in specs:
                q = query(name)
                ys = [r["target"] for r in q["records"]]
                measurements[name] = {"accuracy": q["accuracy"], "loss": q["loss"],
                                      "majority_baseline": max(sum(ys), len(ys)-sum(ys))/len(ys)}
                journal["evaluations"][f"{phase}:{name}"] = {"split": split, "spec": asdict(specs[name]), "records": q["records"]}
            summary[phase] = measurements
            row(phase, measurements["target"], retention=measurements["target"]["accuracy"],
                transfer=measurements["transfer"]["accuracy"], source_accuracy=measurements["source"]["accuracy"])
        status("running", device=device)
        if not resume:
            commit()
        while cursor < len(actions):
            action = read_json(folder / "command.json", {"action": "run"}).get("action", "run")
            if action == "stop":
                commit()
                status("stopped", device=device)
                return summary
            if action == "pause":
                commit()
                status("paused", device=device)
                pause_start = time.perf_counter()
                while read_json(folder / "command.json").get("action") == "pause":
                    time.sleep(0.25)
                totals["paused_seconds"] += time.perf_counter() - pause_start
                continue
            phase = actions[cursor]
            if cursor == 0 or phase != actions[cursor - 1]:
                resource_guard(min_available_mb=128, device=device)
            model.train()
            label = None
            if phase == "pretrain":
                x, y = tensors(specs["source"], cfg.batch_size, "train", cursor * cfg.batch_size, device)
                with timed("training_seconds"):
                    optimizer.zero_grad(set_to_none=True)
                    logits, _, _, _, trace = present(model, x, cfg.delay)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                activity = np.asarray(trace).T
                totals["effective_forward_steps"] += (3 + cfg.delay) * cfg.batch_size
                row(phase, {"accuracy": float((logits.argmax(-1) == y).float().mean()), "loss": float(loss.detach())}, split="train")
            elif phase == "baseline":
                reference = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
                endpoint(phase)
                q = query("target", "validation")
                row("support", q, split="validation", experiences=0)
                label = "pretrain"
            elif phase in {"support", "sequential"}:
                start_index = cfg.train_steps + 1 if phase == "support" else cfg.train_steps + cfg.support_examples + 6
                j = cursor - start_index
                spec = specs["target"] if phase == "support" else TaskSpec(cfg.rule, "source", seed=cfg.seed + 2000, task_cue=True)
                x, y = tensors(spec, 1, "support", j, device)
                with timed("online_seconds"):
                    logits, trace, update = online_update(model, x, y, cfg)
                totals["effective_forward_steps"] += (3 + cfg.delay) * (2 if cfg.model == "sgd" else 1) + (1 if cfg.model == "plastic" else 0)
                activity = np.asarray(trace).T
                journal["experiences"].append({"step": cursor, "phase": phase, "index": j,
                    "target": int(y.item()), "prediction": int(logits.argmax(-1)),
                    "correct": int(logits.argmax(-1).item() == y.item()), "plastic_delta": update["update_norm"],
                    "update_kind": {"plastic": "local", "sgd": "full_episode_sgd", "head_sgd": "head_sgd"}.get(cfg.model, "none"),
                    "input_json": json.dumps(x[0].cpu().tolist()), **connection_metrics(model, reference)})
                if (j + 1) % 8 == 0 or j == cfg.support_examples - 1:
                    q = query("target" if phase == "support" else "source", "validation")
                    old = query("target", "validation") if phase == "sequential" else None
                    row(phase, q, split="validation", experiences=j+1,
                        retention=old["accuracy"] if old else None)
            elif phase in {"after_support", "reset", "reload"}:
                if phase == "reset":
                    model.initial_state(1)  # Evaluator also starts every example from zero.
                if phase == "reload":
                    payload = torch.load(folder / "checkpoint.pt", map_location=device, weights_only=True)
                    reloaded = build_model(model_config(cfg), device)
                    reloaded.load_state_dict(payload["model"])
                    assert all(torch.equal(v, reloaded.state_dict()[k]) for k, v in model.state_dict().items())
                    model = reloaded
                    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
                    optimizer.load_state_dict(payload["optimizer"])
                endpoint(phase)
                label = {"after_support": "fast", "reset": "reset", "reload": "reloaded"}[phase]
            elif phase == "branches":
                branches = {}
                if isinstance(model, NeuroplasticNetwork) and cfg.model == "plastic":
                    for fraction in (0.0, 0.5, 1.0):
                        clone = deepcopy(model)
                        clone.config = deepcopy(model.config)
                        clone.config.consolidation_rate = fraction
                        clone.config.consolidation = True
                        clone.consolidate()
                        preserved = query("target", current_model=clone)
                        clone.reset_fast()
                        branches[str(fraction)] = {"before_erasing": preserved["accuracy"],
                            **{name: query(name, current_model=clone)["accuracy"] for name in specs}}
                        del clone
                summary["consolidation_erase_branches"] = branches
            elif phase == "consolidate":
                model.consolidate()  # Keep residual fast weights: retention is NOT erasure.
                endpoint(phase)
                label = "retained"
            elif phase == "final":
                endpoint(phase)
                summary["adaptation_gain"] = summary["after_support"]["target"]["accuracy"] - summary["baseline"]["target"]["accuracy"]
                summary["reset_loss"] = summary["after_support"]["target"]["accuracy"] - summary["reset"]["target"]["accuracy"]
                summary["reload_loss"] = summary["reset"]["target"]["accuracy"] - summary["reload"]["target"]["accuracy"]
                summary["target_forgetting"] = max(summary[p]["target"]["accuracy"] for p in ("baseline", "after_support", "reset", "reload", "consolidate")) - summary["final"]["target"]["accuracy"]
                summary["source_loss_after_target"] = summary["baseline"]["source"]["accuracy"] - summary["after_support"]["source"]["accuracy"]
                summary["source_forgetting"] = max(summary[p]["source"]["accuracy"] for p in ("baseline", "after_support", "consolidate")) - summary["final"]["source"]["accuracy"]
                summary["transfer_gain"] = summary["after_support"]["transfer"]["accuracy"] - summary["baseline"]["transfer"]["accuracy"]
                rows = [r for r in journal["metrics"] if r["phase"] == "support"]
                reached = [rows[i]["experiences"] for i in range(2, len(rows)) if all(r["accuracy"] > .8 for r in rows[i-2:i+1])]
                summary["experiences_to_80_three_checks"] = reached[0] if reached else None
                summary.update(retention=summary["reload"]["target"]["accuracy"], transfer=summary["after_support"]["transfer"]["accuracy"],
                    device=device, parameters=meta["parameters"], total_learned_values=meta["total_learned_values"],
                    connections=connection_metrics(model, reference))
            cursor += 1
            totals["peak_rss_mb"] = max(totals["peak_rss_mb"], psutil.Process().memory_info().rss / 1024**2)
            # Commit every episode: replay and exported results always agree.
            commit(label)
            status("running", device=device)
        summary.update(elapsed_seconds=elapsed_base + time.perf_counter() - started,
                       timing=totals, peak_vram_allocated_mb=torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0,
                       checkpoint_sha256=hashlib.sha256((folder / "checkpoint.pt").read_bytes()).hexdigest())
        atomic_json(folder / "summary.json", summary)
        status("completed", device=device)
        return summary
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise


def _sample_replay_batch(spec, buf_size: int, step_index: int, count: int, split: str, device: str):
    """Deterministic slice from a fixed buffer of already-seen examples [0, buf_size)."""
    if buf_size <= 0 or count <= 0:
        return None, None
    start = (step_index * count) % buf_size
    if start + count <= buf_size:
        return tensors(spec, count, split, start, device)
    first = buf_size - start
    x1, y1 = tensors(spec, first, split, start, device)
    x2, y2 = tensors(spec, count - first, split, 0, device)
    return torch.cat((x1, x2), dim=0), torch.cat((y1, y2), dim=0)


@torch.no_grad()
def _dale_interference_ratio(model, w_rec_ref: Tensor, spec: TaskSpec, device: str, delay: int) -> float | None:
    if not isinstance(model, NeuroplasticNetwork):
        return None
    was_training = model.training
    model.eval()
    x, _ = tensors(spec, 256, "validation", 0, device)
    _, _, pre_state, _, _ = present(model, x, delay)
    h_pre = pre_state["h"]
    diff = model.effective_recurrent() - w_rec_ref.to(device)
    num = float(F.linear(h_pre, diff).norm().item())
    den = max(float(h_pre.norm().item()), 1e-8)
    model.train(was_training)
    return num / den


def run_v3(cfg, folder, resume=False):
    """Protocol 3 (Phase 2): 1-step symmetric 3-factor plasticity, 3-layer OWM and matched replay."""
    from .phase2_diagnostics import spectrum_diagnostics

    cfg.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"pid": os.getpid(), "process_created": psutil.Process().create_time()}
    cursor = 0
    actions = (["pretrain"] * cfg.train_steps + ["baseline"] + ["support"] * cfg.support_examples
               + ["after_support", "reset", "reload", "branches", "consolidate"]
               + ["sequential"] * cfg.support_examples + ["final"])

    def status(value, **extra):
        atomic_json(folder / "status.json", {**identity, "status": value, "step": cursor,
                    "total_steps": len(actions), **extra})

    status("starting")
    try:
        resource_guard(min_available_mb=128)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = select_device(cfg.device)
        seed_everything(cfg.seed)
        model = build_model(model_config(cfg), device)
        target_col_norm = initial_input_column_norm(model)
        if cfg.normalize_input_columns:
            normalize_input_columns_(model, target_col_norm)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        journal = {"metrics": [], "experiences": [], "evaluations": {}}
        summary = {"source": "real_synthetic", "protocol": PROTOCOL_V3, "model": cfg.model,
                   "seed": cfg.seed, "hidden_size": cfg.hidden_size, "study_role": cfg.study_role}
        reference = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        w_rec_baseline = model.effective_recurrent().detach().cpu().clone() if isinstance(model, NeuroplasticNetwork) else None
        totals = {"training_seconds": 0.0, "online_seconds": 0.0, "evaluation_seconds": 0.0,
                  "io_seconds": 0.0, "paused_seconds": 0.0, "effective_forward_steps": 0,
                  "peak_rss_mb": psutil.Process().memory_info().rss / 1024**2}
        elapsed_base = 0.0
        activity = np.empty((cfg.hidden_size, 0), dtype=np.float32)

        if resume:
            payload = torch.load(folder / "checkpoint.pt", map_location=device, weights_only=True)
            if payload["config"] != asdict(cfg) or payload["code_hash"] != code_hash():
                raise ValueError("La configuración o el código cambió; creá otra corrida")
            model.load_state_dict(payload["model"])
            optimizer.load_state_dict(payload["optimizer"])
            cursor, journal, summary = payload["next_index"], payload["journal"], payload["summary"]
            reference, totals, elapsed_base = payload["reference"], payload["totals"], payload["elapsed"]
            target_col_norm = float(payload.get("target_col_norm", target_col_norm))
            w_rec_baseline = payload.get("w_rec_baseline", w_rec_baseline)
            activity = np.asarray(payload["activity"], dtype=np.float32)
            torch.set_rng_state(payload["rng_cpu"].cpu())
            if device == "cuda" and payload["rng_cuda"]:
                torch.cuda.set_rng_state_all([s.cpu() for s in payload["rng_cuda"]])
            _project(folder, journal)
        else:
            if (folder / "checkpoint.pt").exists():
                raise ValueError("Ya existe un checkpoint: usá reanudar o una carpeta nueva")
            atomic_json(folder / "config.json", asdict(cfg))

        specs = specs_for(cfg)
        split = "validation" if cfg.study_role == "development" else "test"
        owm_buf_vals = 0
        if isinstance(model, NeuroplasticNetwork) and cfg.owm_gamma > 0:
            owm_buf_vals += model.owm_out_cov_cons.numel() + model.owm_out_projector.numel()
            if cfg.model == "plastic" and cfg.recurrent_plasticity:
                owm_buf_vals += model.owm_rec_cov_cons.numel() + model.owm_rec_projector.numel()
            if cfg.model == "plastic" and cfg.input_plasticity:
                owm_buf_vals += model.owm_in_cov_cons.numel() + model.owm_in_projector.numel()
        credit = ("none" if cfg.model == "frozen"
                  else "full_episode_bptt" if cfg.model == "sgd"
                  else "readout_sgd" if cfg.model == "head_sgd"
                  else "symmetric_1step_readout_projection_no_bptt" if cfg.recurrent_rule == "error_3factor"
                  else "scalar_confidence_hebbian")
        meta = {
            "source": "real_synthetic", "protocol": PROTOCOL_V3, "code_sha256": code_hash(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "learned_buffer_values": sum(
                b.numel() for n, b in model.named_buffers()
                if cfg.model == "plastic" and n.endswith(("_fast", "_consolidated"))
                and (cfg.recurrent_plasticity or not n.startswith("recurrent_"))
                and (cfg.input_plasticity or not n.startswith("input_"))
            ),
            "owm_buffer_values": owm_buf_vals,
            "persistent_buffer_values": sum(b.numel() for b in model.buffers()),
            "source_examples": cfg.train_steps * cfg.batch_size,
            "online_update_steps_per_phase": cfg.support_examples,
            "online_batch_size": cfg.online_batch_size,
            "online_labeled_examples": 2 * cfg.support_examples * cfg.online_batch_size,
            "delay_steps": cfg.delay, "query_split": split, "device": device,
            "torch": str(torch.__version__), "numpy": np.__version__, "hardware": resource_status(),
            "recurrent_credit_assignment": credit,
            "pre_centering": "per_neuron_ema_bias_corrected",
            "owm_normalization": "mean_covariance_per_consolidated_task",
            "owm_readout_includes_bias": bool(cfg.owm_gamma > 0),
            "owm_input_includes_bias": bool(cfg.owm_gamma > 0 and cfg.input_plasticity),
            "normalize_input_columns": bool(cfg.normalize_input_columns),
            "replay_buffer_size": cfg.replay_buffer_size,
            "replay_policy": ("fixed_seen_pretrain_and_support_buffer_equal_gradient_steps"
                              if cfg.replay_buffer_size > 0 else "none"),
            "temporal_state": "Reset for EVERY example; checkpoints occur only between episodes.",
            "activity_scope": "Mean over last evaluated batch, per tick; not population history across training.",
        }
        meta["total_learned_values"] = meta["parameters"] + meta["learned_buffer_values"] + meta["owm_buffer_values"]
        atomic_json(folder / "metadata.json", meta)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()

        def sync():
            if device == "cuda":
                torch.cuda.synchronize()

        @contextmanager
        def timed(key):
            sync()
            start = time.perf_counter()
            yield
            sync()
            totals[key] += time.perf_counter() - start

        def snap(label=None):
            values = {k: np.asarray(v) for k, v in model.snapshot().items() if not isinstance(v, dict)}
            values.update(activity=activity, activity_step=np.asarray(cursor),
                          activity_phase=np.asarray(actions[max(0, cursor - 1)]),
                          activity_scope=np.asarray(meta["activity_scope"]))
            name = "snapshot" + (f"-{label}" if label else "") + ".npz"
            temp = folder / (name + ".tmp.npz")
            np.savez_compressed(temp, **values)
            os.replace(temp, folder / name)

        def commit(label=None):
            with timed("io_seconds"):
                payload = {
                    "format_version": 3, "config": asdict(cfg), "code_hash": code_hash(),
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "next_index": cursor, "summary": summary, "journal": journal,
                    "reference": reference, "totals": totals,
                    "target_col_norm": target_col_norm, "w_rec_baseline": w_rec_baseline,
                    "elapsed": elapsed_base + time.perf_counter() - started,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                    "activity": activity.tolist(), "temporal_state": {},
                }
                temp = folder / "checkpoint.tmp"
                torch.save(payload, temp)
                os.replace(temp, folder / "checkpoint.pt")
                if label:
                    import shutil
                    shutil.copyfile(folder / "checkpoint.pt", folder / f"checkpoint-{label}.pt")
                _project(folder, journal)
                snap(label)
                if label:
                    snap()

        def query(name, query_split=split, current_model=None):
            nonlocal activity
            with timed("evaluation_seconds"):
                q = evaluate(current_model or model, specs[name], cfg.query_examples, device, cfg.delay, query_split)
            activity = q["activity"]
            return q

        def row(phase, q, **extra):
            changes = connection_metrics(model, reference)
            if phase == "pretrain":
                for key in ("parameter_delta_norm", "recurrent_parameter_delta_norm", "readout_parameter_delta_norm"):
                    changes[key] = None
            journal["metrics"].append({
                "step": cursor, "phase": phase, "model": cfg.model,
                "loss": q["loss"], "accuracy": q["accuracy"], "split": extra.pop("split", split),
                "elapsed_seconds": elapsed_base + time.perf_counter() - started,
                **changes, **extra,
            })

        def endpoint(phase):
            measurements = {}
            for name in specs:
                q = query(name)
                ys = [r["target"] for r in q["records"]]
                measurements[name] = {"accuracy": q["accuracy"], "loss": q["loss"],
                                      "majority_baseline": max(sum(ys), len(ys) - sum(ys)) / len(ys)}
                journal["evaluations"][f"{phase}:{name}"] = {"split": split, "spec": asdict(specs[name]), "records": q["records"]}
            summary[phase] = measurements
            row(phase, measurements["target"], retention=measurements["target"]["accuracy"],
                transfer=measurements["transfer"]["accuracy"], source_accuracy=measurements["source"]["accuracy"])

        status("running", device=device)
        if not resume:
            commit()

        pretrain_seen = cfg.train_steps * cfg.batch_size
        source_buf_size = min(cfg.replay_buffer_size, pretrain_seen)
        if cfg.replay_buffer_size > 0 and cfg.model == "sgd":
            support_new_seen = (
                cfg.support_examples * (cfg.online_batch_size // 2)
                if cfg.online_batch_size >= 2
                else cfg.support_examples - (cfg.support_examples // 3)
            )
        else:
            support_new_seen = cfg.support_examples * cfg.online_batch_size
        target_buf_size = min(cfg.replay_buffer_size, support_new_seen)
        eval_interval = max(1, cfg.support_examples // 8)

        while cursor < len(actions):
            action = read_json(folder / "command.json", {"action": "run"}).get("action", "run")
            if action == "stop":
                commit()
                status("stopped", device=device)
                return summary
            if action == "pause":
                commit()
                status("paused", device=device)
                pause_start = time.perf_counter()
                while read_json(folder / "command.json").get("action") == "pause":
                    time.sleep(0.25)
                totals["paused_seconds"] += time.perf_counter() - pause_start
                continue
            phase = actions[cursor]
            if cursor == 0 or phase != actions[cursor - 1]:
                resource_guard(min_available_mb=128, device=device)
            model.train()
            label = None
            should_commit = False

            if phase == "pretrain":
                x, y = tensors(specs["source"], cfg.batch_size, "train", cursor * cfg.batch_size, device)
                with timed("training_seconds"):
                    optimizer.zero_grad(set_to_none=True)
                    logits, _, _, _, trace = present(model, x, cfg.delay)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if cfg.normalize_input_columns:
                        normalize_input_columns_(model, target_col_norm)
                activity = np.asarray(trace).T
                ticks = x.shape[1] if x.ndim == 3 else (3 + cfg.delay)
                totals["effective_forward_steps"] += ticks * cfg.batch_size
                if (cursor + 1) % max(1, cfg.train_steps // 10) == 0 or cursor == cfg.train_steps - 1:
                    row(phase, {"accuracy": float((logits.argmax(-1) == y).float().mean()), "loss": float(loss.detach())}, split="train")
                should_commit = (cursor + 1) % cfg.checkpoint_every == 0 or cursor == cfg.train_steps - 1

            elif phase == "baseline":
                reference = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
                if isinstance(model, NeuroplasticNetwork):
                    w_rec_baseline = model.effective_recurrent().detach().cpu().clone()
                    if cfg.owm_gamma > 0:
                        # Consolidate Task A normalized covariance on already-seen pretrain examples (train split only).
                        cov_n = min(256, pretrain_seen)
                        with torch.no_grad():
                            model.eval()
                            x_cov, _ = tensors(specs["source"], cov_n, "train", 0, device)
                            _, st_cov, pre_cov, _, _ = present(model, x_cov, cfg.delay)
                            model.observe_owm(
                                h_out=st_cov["h"],
                                h_pre=pre_cov["h"],
                                x_in=x_cov if cfg.input_plasticity else None,
                            )
                            saved_rate = model.config.consolidation_rate
                            saved_cons = model.config.consolidation
                            model.config.consolidation_rate = 1.0
                            model.config.consolidation = True
                            model.consolidate()
                            model.config.consolidation_rate = saved_rate
                            model.config.consolidation = saved_cons
                            model.train()
                        summary["baseline_owm"] = {
                            "out_effective_rank": spectrum_diagnostics(model.owm_out_cov_cons)["effective_rank"],
                            "rec_effective_rank": spectrum_diagnostics(model.owm_rec_cov_cons)["effective_rank"],
                            "in_effective_rank": (spectrum_diagnostics(model.owm_in_cov_cons)["effective_rank"]
                                                  if cfg.input_plasticity else None),
                        }
                endpoint(phase)
                q = query("target", "validation")
                row("support", q, split="validation", experiences=0)
                label = "pretrain"
                should_commit = True

            elif phase in {"support", "sequential"}:
                start_index = cfg.train_steps + 1 if phase == "support" else cfg.train_steps + cfg.support_examples + 6
                j = cursor - start_index
                new_spec = specs["target"] if phase == "support" else TaskSpec(cfg.rule, "source", delay=cfg.delay, seed=cfg.seed + 2000, task_cue=True)
                bs = cfg.online_batch_size
                used_replay = False
                if cfg.replay_buffer_size > 0 and cfg.model == "sgd":
                    rep_spec = specs["source"] if phase == "support" else specs["target"]
                    rep_split = "train" if phase == "support" else "support"
                    rep_buf = source_buf_size if phase == "support" else target_buf_size
                    if bs >= 2 and rep_buf > 0:
                        n_new = bs // 2
                        n_rep = bs - n_new
                        x_new, y_new = tensors(new_spec, n_new, "support", j * n_new, device)
                        x_rep, y_rep = _sample_replay_batch(rep_spec, rep_buf, j, n_rep, rep_split, device)
                        x = torch.cat((x_new, x_rep), dim=0)
                        y = torch.cat((y_new, y_rep), dim=0)
                        used_replay = True
                    elif bs == 1 and rep_buf > 0 and (j % 3 == 2):
                        # Equal total gradient steps (64): deterministic 2-new : 1-replay ratio.
                        x, y = _sample_replay_batch(rep_spec, rep_buf, j // 3, 1, rep_split, device)
                        used_replay = True
                    else:
                        new_idx = j - (j // 3) if (bs == 1 and rep_buf > 0) else j
                        x, y = tensors(new_spec, bs, "support", new_idx * bs, device)
                else:
                    x, y = tensors(new_spec, bs, "support", j * bs, device)

                with timed("online_seconds"):
                    logits, trace, update = online_update(model, x, y, cfg)
                ticks = x.shape[1] if x.ndim == 3 else (3 + cfg.delay)
                totals["effective_forward_steps"] += ticks * x.shape[0] * (2 if cfg.model == "sgd" else 1) + (x.shape[0] if cfg.model == "plastic" else 0)
                activity = np.asarray(trace).T
                preds = logits.argmax(-1)
                batch_acc = float((preds == y).float().mean().item())
                journal["experiences"].append({
                    "step": cursor, "phase": phase, "index": j, "batch_size": int(x.shape[0]),
                    "used_replay": int(used_replay),
                    "target": int(y[0].item()), "prediction": int(preds[0].item()),
                    "correct": batch_acc, "plastic_delta": update["update_norm"],
                    "update_kind": {"plastic": "local", "sgd": "full_episode_sgd", "head_sgd": "head_sgd"}.get(cfg.model, "none"),
                    **connection_metrics(model, reference),
                })
                if (j + 1) % eval_interval == 0 or j == cfg.support_examples - 1:
                    q = query("target" if phase == "support" else "source", "validation")
                    old = query("target" if phase == "sequential" else "source", "validation")
                    row(phase, q, split="validation", experiences=(j + 1) * bs,
                        retention=old["accuracy"])
                should_commit = (j + 1) % cfg.checkpoint_every == 0 or j == cfg.support_examples - 1

            elif phase in {"after_support", "reset", "reload"}:
                if phase == "reset":
                    model.initial_state(1)
                if phase == "reload":
                    payload = torch.load(folder / "checkpoint.pt", map_location=device, weights_only=True)
                    reloaded = build_model(model_config(cfg), device)
                    reloaded.load_state_dict(payload["model"])
                    assert all(torch.equal(v, reloaded.state_dict()[k]) for k, v in model.state_dict().items())
                    model = reloaded
                    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
                    optimizer.load_state_dict(payload["optimizer"])
                if phase == "after_support" and w_rec_baseline is not None:
                    summary["recurrent_dale_interference_after_support"] = _dale_interference_ratio(
                        model, w_rec_baseline, specs["source"], device, cfg.delay
                    )
                endpoint(phase)
                label = {"after_support": "fast", "reset": "reset", "reload": "reloaded"}[phase]
                should_commit = True

            elif phase == "branches":
                branches = {}
                if isinstance(model, NeuroplasticNetwork) and cfg.model == "plastic":
                    for fraction in (0.0, 0.5, 1.0):
                        clone = deepcopy(model)
                        clone.config = deepcopy(model.config)
                        clone.config.consolidation_rate = fraction
                        clone.config.consolidation = True
                        clone.consolidate()
                        preserved = query("target", current_model=clone)
                        clone.reset_fast()
                        branches[str(fraction)] = {
                            "before_erasing": preserved["accuracy"],
                            **{name: query(name, current_model=clone)["accuracy"] for name in specs},
                        }
                        del clone
                summary["consolidation_erase_branches"] = branches
                should_commit = True

            elif phase == "consolidate":
                model.consolidate()
                endpoint(phase)
                label = "retained"
                should_commit = True

            elif phase == "final":
                if w_rec_baseline is not None:
                    summary["recurrent_dale_interference_final"] = _dale_interference_ratio(
                        model, w_rec_baseline, specs["source"], device, cfg.delay
                    )
                endpoint(phase)
                summary["adaptation_gain"] = summary["after_support"]["target"]["accuracy"] - summary["baseline"]["target"]["accuracy"]
                summary["reset_loss"] = summary["after_support"]["target"]["accuracy"] - summary["reset"]["target"]["accuracy"]
                summary["reload_loss"] = summary["reset"]["target"]["accuracy"] - summary["reload"]["target"]["accuracy"]
                summary["target_forgetting"] = max(summary[p]["target"]["accuracy"] for p in ("baseline", "after_support", "reset", "reload", "consolidate")) - summary["final"]["target"]["accuracy"]
                summary["source_loss_after_target"] = summary["baseline"]["source"]["accuracy"] - summary["after_support"]["source"]["accuracy"]
                summary["source_forgetting"] = max(summary[p]["source"]["accuracy"] for p in ("baseline", "after_support", "consolidate")) - summary["final"]["source"]["accuracy"]
                summary["transfer_gain"] = summary["after_support"]["transfer"]["accuracy"] - summary["baseline"]["transfer"]["accuracy"]
                summary["cl_mean_accuracy"] = 0.25 * (
                    summary["after_support"]["target"]["accuracy"]
                    + summary["after_support"]["source"]["accuracy"]
                    + summary["final"]["target"]["accuracy"]
                    + summary["final"]["source"]["accuracy"]
                )
                rows = [r for r in journal["metrics"] if r["phase"] == "support"]
                reached = [rows[i]["experiences"] for i in range(2, len(rows)) if all(r["accuracy"] > .8 for r in rows[i - 2 : i + 1])]
                summary["experiences_to_80_three_checks"] = reached[0] if reached else None
                summary.update(
                    retention=summary["reload"]["target"]["accuracy"],
                    transfer=summary["after_support"]["transfer"]["accuracy"],
                    device=device, parameters=meta["parameters"],
                    total_learned_values=meta["total_learned_values"],
                    connections=connection_metrics(model, reference),
                )
                should_commit = True

            cursor += 1
            totals["peak_rss_mb"] = max(totals["peak_rss_mb"], psutil.Process().memory_info().rss / 1024**2)
            if should_commit or cursor == len(actions):
                commit(label)
            status("running", device=device)

        summary.update(
            elapsed_seconds=elapsed_base + time.perf_counter() - started,
            timing=totals,
            peak_vram_allocated_mb=torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0,
            checkpoint_sha256=hashlib.sha256((folder / "checkpoint.pt").read_bytes()).hexdigest(),
        )
        atomic_json(folder / "summary.json", summary)
        status("completed", device=device)
        return summary
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
