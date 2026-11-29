r"""Auditoría acotada: no altera código del producto ni las corridas originales.

Ejecutar con .venv\Scripts\python.exe reports\audit_phase1\checks.py.
Las únicas actualizaciones de aprendizaje adicionales son las pruebas unitarias,
un paso de diagnóstico de 16 unidades y un ensayo de fallo de siete pasos.
Las mediciones principales reutilizan modelos ya guardados, sin entrenarlos.
"""
from __future__ import annotations

import copy
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from arnp import runner
from arnp.config import ExperimentConfig
from arnp.models import ModelConfig, build_model
from arnp.tasks import TaskSpec, sample_batch

FAST_NAMES = ("recurrent_fast", "readout_fast", "bias_fast")
SLOW_NAMES = ("recurrent_consolidated", "readout_consolidated", "bias_consolidated")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def statehash(model):
    return hashlib.sha256(b"".join(k.encode() + v.detach().cpu().numpy().tobytes()
                                   for k, v in model.state_dict().items())).hexdigest()


def csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def score(model, cfg, context="source", rule=None):
    return runner.evaluate(model, TaskSpec(rule=rule or cfg.target_rule,
                           context=context, seed=cfg.seed + 1000), cfg.query_examples,
                           "cpu", cfg.delay, split="test")


def restore_fast(folder, cfg):
    # Stable parameters do not change during local support. The retained
    # checkpoint supplies them; the original fast snapshot supplies ALL six
    # plastic buffers, including biases. This is an explicitly derived state.
    model, _ = runner.load_model(folder / "checkpoint-retained.pt", "cpu")
    with np.load(folder / "snapshot-fast.npz", allow_pickle=False) as snap, torch.no_grad():
        for name in FAST_NAMES + SLOW_NAMES + ("plastic_updates", "consolidation_steps"):
            getattr(model, name).copy_(torch.as_tensor(snap[name].copy()))
        assert np.allclose(model.effective_recurrent().detach().numpy(), snap["recurrent"], atol=1e-7)
        effective_head = model.readout.weight + model.readout_fast + model.readout_consolidated
        assert np.allclose(effective_head.detach().numpy(), snap["readout"], atol=1e-7)
    return model


def audit_saved(manifest):
    replay, sgd, stale = [], [], []
    for entry in manifest["runs"]:
        folder = ROOT / "runs" / entry["run_id"]
        cfg = ExperimentConfig(**entry["config"])
        summary = read(folder / "summary.json")
        assert read(folder / "config.json") == entry["config"]
        assert filehash(folder / "checkpoint.pt") == summary["checkpoint_sha256"]
        model, _ = runner.load_model(folder / "checkpoint-retained.pt", "cpu")
        before = statehash(model)
        target, transfer = score(model, cfg), score(model, cfg, "transfer")
        assert before == statehash(model), entry["run_id"]
        assert target["accuracy"] == summary["retention"]
        assert transfer["accuracy"] == summary["transfer"]
        recorded = read(folder / "evaluation.json")
        assert target["records"] == recorded["retention"]
        assert transfer["records"] == recorded["transfer"]
        x, y = sample_batch(TaskSpec(rule=cfg.target_rule, seed=cfg.seed + 1000),
                            cfg.query_examples, "test")
        with torch.no_grad():
            logits, _, _, _, _ = runner.present(model, x, cfg.delay)
            direct_accuracy = float((logits.argmax(-1) == y).float().mean())
            direct_loss = float(-logits.log_softmax(-1)[torch.arange(len(y)), y].mean())
        assert direct_accuracy == target["accuracy"]
        assert abs(direct_loss - target["loss"]) < 1e-5
        old_rule = (x[:, 0] > 0).long()
        replay.append({"run_id": entry["run_id"], "retention": target["accuracy"],
                       "transfer": transfer["accuracy"], "loss": target["loss"],
                       "fraction_predictions_following_bit0": float((logits.argmax(-1) == old_rule).float().mean()),
                       "evaluation_read_only": True, "raw_records_match": True})
        with (np.load(folder / "snapshot-retained.npz", allow_pickle=False) as retained,
              np.load(folder / "snapshot.npz", allow_pickle=False) as final):
            if np.array_equal(retained["activity"], final["activity"]):
                stale.append(entry["run_id"])
        if cfg.model == "sgd":
            with (np.load(folder / "snapshot-pretrain.npz", allow_pickle=False) as pre,
                  np.load(folder / "snapshot-fast.npz", allow_pickle=False) as post):
                curves = csv_rows(folder / "metrics.csv")
                support = [r for r in curves if r["phase"] == "support"]
                sgd.append({"run_id": entry["run_id"], "online_updates": int(post["online_updates"]),
                            "recurrent_weight_delta_norm": float(np.linalg.norm(post["recurrent"] - pre["recurrent"])),
                            "readout_weight_delta_norm": float(np.linalg.norm(post["readout"] - pre["readout"])),
                            "reported_fast_norm": float(support[-1]["fast_norm"]),
                            "validation_loss_first": float(support[0]["loss"]),
                            "validation_loss_last": float(support[-1]["loss"])})
    return replay, sgd, stale


def audit_plastic_snapshots():
    rows = []
    for seed in (7, 19, 31):
        folder = ROOT / "runs" / f"suite-plastic-h64-s{seed}-n80"
        cfg = ExperimentConfig(**read(folder / "config.json"))
        historical = read(folder / "summary.json")
        model = restore_fast(folder, cfg)
        original_signature = statehash(model)
        fast = score(model, cfg)
        assert fast["accuracy"] == historical["target_after_fast"]
        assert statehash(model) == original_signature
        derived = OUT / f"derived-fast-state-s{seed}.pt"
        torch.save({"config": cfg.to_dict(), "model": model.state_dict(),
                    "provenance": "audit reconstruction from retained checkpoint and original fast snapshot"}, derived)
        loaded, _ = runner.load_model(derived, "cpu")
        assert statehash(loaded) == original_signature
        assert score(loaded, cfg)["records"] == fast["records"]
        fast_transfer = score(model, cfg, "transfer")
        rec_removed = copy.deepcopy(model)
        rec_removed.recurrent_fast.zero_()
        head_removed = copy.deepcopy(model)
        head_removed.readout_fast.zero_()
        head_removed.bias_fast.zero_()
        endpoint_ablations = {
            "remove_only_recurrent_fast": {"accuracy": score(rec_removed, cfg)["accuracy"],
                                            "transfer": score(rec_removed, cfg, "transfer")["accuracy"]},
            "remove_only_readout_fast_and_bias": {"accuracy": score(head_removed, cfg)["accuracy"],
                                                  "transfer": score(head_removed, cfg, "transfer")["accuracy"]},
            "scope": "Post-learning intervention only; does not replace an ablation during acquisition",
        }
        controls = []
        for rate in (0.0, 0.5, 1.0):
            controlled = copy.deepcopy(model)
            controlled.config = replace(controlled.config, consolidation_rate=rate)
            before_consolidation = score(controlled, cfg)
            controlled.consolidate()
            after_consolidation = score(controlled, cfg)
            # Consolidation alone must preserve predictions; resetting the fast
            # remainder is the separate intervention under investigation.
            assert before_consolidation["records"] == after_consolidation["records"]
            controlled.reset_fast()
            final = score(controlled, cfg)
            controls.append({"copied_fraction": rate, "after_copy_before_erasing_fast": after_consolidation["accuracy"],
                             "after_erasing_fast": final["accuracy"],
                             "transfer_after_erasing_fast": score(controlled, cfg, "transfer")["accuracy"]})
        rows.append({"seed": seed, "derived_not_original_checkpoint": True,
                     "fast_accuracy_after_state_reset_and_reload": fast["accuracy"],
                     "fast_context_transfer_diagnostic": fast_transfer["accuracy"],
                     "recurrent_fast_norm": float(model.recurrent_fast.norm()),
                     "readout_fast_norm": float(model.readout_fast.norm()),
                     "bias_fast_norm": float(model.bias_fast.norm()),
                     "weights_roundtrip_exact": True, "controls": controls,
                     "endpoint_ablations": endpoint_ablations})
    return rows


def audit_local_rule():
    cfg = ModelConfig(hidden_size=16, seed=103)
    model = build_model(cfg)
    x, y = sample_batch(TaskSpec(seed=103), 4, "support")
    logits, state, pre, current, _ = runner.present(model, x)
    w = model.readout.weight.detach().clone().requires_grad_()
    b = model.readout.bias.detach().clone().requires_grad_()
    loss = F.cross_entropy(F.linear(state["h"].detach(), w, b), y)
    gw, gb = torch.autograd.grad(loss, (w, b))
    before = statehash(model)
    model.adapt(current, y, pre, modulator=0.0)
    assert statehash(model) == before
    update = model.adapt(current, y, pre, modulator=1.0)
    error_w = float((model.readout_fast + cfg.plastic_lr * gw).abs().max())
    error_b = float((model.bias_fast + cfg.plastic_lr * gb).abs().max())
    assert error_w < 1e-7 and error_b < 1e-7
    assert torch.all(model.effective_recurrent() * model.source_sign >= 0)
    return {"readout_delta_equals_supervised_gradient_step": True,
            "weight_max_abs_error": error_w, "bias_max_abs_error": error_b,
            "gate_zero_blocks_changes": True, "signs_valid": True,
            "activation_time_scales": len(torch.unique(model.activation_alpha)),
            "memory_time_scales": len(torch.unique(model.memory_alpha)),
            "adaptation_changed": bool(state["adaptation"].norm() > 0),
            "memory_changed": bool(state["memory"].norm() > 0),
            "update_norm": update["update_norm"]}


def audit_interrupted_logging():
    cfg = ExperimentConfig(hidden_size=16, train_steps=1, batch_size=4, support_examples=2,
                           query_examples=8, checkpoint_every=1, device="cpu", seed=118)
    # Every rerun gets a new diagnostic folder; no scientific run is overwritten.
    folder = Path(tempfile.mkdtemp(prefix="interrupted-logging-", dir=OUT))
    original = runner._append_csv

    def fail_after_checkpoint(path, row, fields):
        if row.get("phase") == "retention_transfer":
            raise RuntimeError("Intentional audit interruption after checkpoint, before evaluation log")
        return original(path, row, fields)

    runner._append_csv = fail_after_checkpoint
    try:
        try:
            runner.run_experiment(cfg, folder)
        except RuntimeError as error:
            assert str(error).startswith("Intentional audit interruption")
    finally:
        runner._append_csv = original
    runner.run_experiment(cfg, folder, resume=True)
    phases = [r["phase"] for r in csv_rows(folder / "metrics.csv")]
    return {"probe_folder": str(folder.relative_to(ROOT)),
            "final_status": read(folder / "status.json")["status"],
            "summary_has_retention": "retention" in read(folder / "summary.json"),
            "metrics_has_retention_row": "retention_transfer" in phases,
            "evaluation_json_exists": (folder / "evaluation.json").exists(),
            "tiny_training_steps": 1, "online_examples": 4}


def main():
    OUT.mkdir(exist_ok=True)
    source = read(ROOT / "reports/reproducibility_manifest.json")
    changed = [name for name, expected in source["source_fingerprint"]["files"].items()
               if filehash(ROOT / name) != expected]
    old_hashes = {str(p.relative_to(ROOT)): filehash(p) for p in (ROOT / "runs").rglob("*") if p.is_file()}
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "source_files_changed_since_pilot": changed,
              "scope": "CPU audit, existing checkpoints; diagnostic controls are exploratory, not a new confirmatory study"}
    print("Re-running existing tests on CPU", flush=True)
    result["pytest_exit_code"] = int(pytest.main([str(ROOT / "tests"), "-q", "--tb=short",
                            "--basetemp", str(OUT / "pytest_temp"), "--junitxml", str(OUT / "pytest.xml")]))
    torch.set_num_threads(2)
    print("Replaying 27 original retained checkpoints and raw evaluation records", flush=True)
    result["saved_replay"], result["sgd_actual_changes"], result["final_activity_identical_to_retained"] = audit_saved(source)
    print("Checking reconstructed fast-state persistence and 0/50/100% copy controls; no fitting", flush=True)
    result["fast_state_diagnostics"] = audit_plastic_snapshots()
    result["local_rule"] = audit_local_rule()
    result["interruption_probe"] = audit_interrupted_logging()
    result["original_run_files_unchanged"] = all(filehash(ROOT / p) == expected for p, expected in old_hashes.items())
    assert result["original_run_files_unchanged"]
    (OUT / "evidence.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"saved_replay", "final_activity_identical_to_retained"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
