"""Independent CPU replay verification of every Phase 2 final run (Batteries 2.1 and 2.2).

Does not train or modify run artifacts. Verifies SHA-256 hashes, read-only evaluation,
split disjointness, per-example predictions and erasure branches on CPU.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from arnp.config import ExperimentConfig
from arnp.control import atomic_json, read_json
from arnp.runner import evaluate, load_model
from arnp.study_runner import code_hash, specs_for
from arnp.tasks import example_ids


def verify_battery(prefix: str, manifest_path: Path, expected_runs: int) -> list[dict]:
    manifest = read_json(manifest_path)
    assert manifest, f"Falta manifiesto: {manifest_path}"
    assert manifest["code_sha256"] == code_hash(), f"Código diferente del estudio en {prefix}"
    records = []
    for folder in sorted((ROOT / "runs").glob(f"{prefix}-final-*")):
        summary, cfg_dict, saved = (read_json(folder / f"{name}.json") for name in ("summary", "config", "evaluation"))
        assert summary and cfg_dict["seed"] in manifest["final_seeds"], folder.name
        cfg = ExperimentConfig(**cfg_dict)
        assert hashlib.sha256((folder / "checkpoint.pt").read_bytes()).hexdigest() == summary["checkpoint_sha256"]
        results = []
        fast_model = None
        for phase, filename in [("baseline", "pretrain"), ("after_support", "fast"), ("reset", "reset"),
                                ("reload", "reloaded"), ("consolidate", "retained"), ("final", None)]:
            model, _ = load_model(folder / (f"checkpoint-{filename}.pt" if filename else "checkpoint.pt"), "cpu")
            if phase == "after_support":
                fast_model = model
            before = {k: v.clone() for k, v in model.state_dict().items()}
            for task, spec in specs_for(cfg).items():
                test_ids = set(example_ids(spec, cfg.query_examples, "test"))
                assert not test_ids.intersection(example_ids(spec, cfg.support_examples * cfg.online_batch_size, "support"))
                assert not test_ids.intersection(example_ids(spec, cfg.query_examples, "validation"))
                q = evaluate(model, spec, cfg.query_examples, "cpu", cfg.delay, "test")
                expected = summary[phase][task]
                assert q["accuracy"] == expected["accuracy"], (folder.name, phase, task, q["accuracy"], expected["accuracy"])
                assert abs(q["loss"] - expected["loss"]) < 1e-5, (folder.name, phase, task, "loss")
                assert q["records"] == saved[f"{phase}:{task}"]["records"], (folder.name, phase, task, "records")
                results.append({"phase": phase, "task": task, "accuracy": q["accuracy"], "loss": q["loss"]})
            assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
        if summary.get("consolidation_erase_branches"):
            assert fast_model is not None
            for fraction, branch in summary["consolidation_erase_branches"].items():
                clone = deepcopy(fast_model)
                clone.config = deepcopy(fast_model.config)
                clone.config.consolidation_rate = float(fraction)
                clone.config.consolidation = True
                clone.consolidate()
                spec = specs_for(cfg)["target"]
                assert evaluate(clone, spec, cfg.query_examples, "cpu", cfg.delay, "test")["accuracy"] == branch["before_erasing"]
                clone.reset_fast()
                for task, spec in specs_for(cfg).items():
                    assert evaluate(clone, spec, cfg.query_examples, "cpu", cfg.delay, "test")["accuracy"] == branch[task]
        records.append({
            "run": folder.name, "battery": manifest["battery"], "checkpoint_hash_valid": True,
            "per_example_predictions_match": True, "evaluation_read_only": True,
            "splits_disjoint_by_identifier": True, "erasure_branches_reproduced": True,
            "measurements": results,
        })
        print(f"Verificada en CPU: {folder.name}", flush=True)
    assert len(records) == expected_runs, f"Esperadas {expected_runs} corridas en {prefix}, encontradas {len(records)}"
    return records


def main() -> None:
    torch.set_num_threads(2)
    report = ROOT / "reports" / "phase2_study"
    b21 = verify_battery("phase2v1-b21", report / "battery_2_1" / "manifest.json", expected_runs=30)
    b22 = verify_battery("phase2v1-b22", report / "battery_2_2" / "manifest.json", expected_runs=40)
    all_runs = b21 + b22
    total_evals = sum(len(r["measurements"]) for r in all_runs)
    atomic_json(report / "cpu_verification.json", {
        "source": "real_synthetic", "verified_runs": len(all_runs),
        "battery_2_1_runs": len(b21), "battery_2_2_runs": len(b22),
        "verified_evaluations": total_evals,
        "current_code_matches_study": True, "loss_tolerance": 1e-5, "runs": all_runs,
    })
    print(f"{len(all_runs)} corridas (30 B2.1 + 40 B2.2), {total_evals} evaluaciones y todas las ramas de borrado verificadas en CPU.")


if __name__ == "__main__":
    main()
