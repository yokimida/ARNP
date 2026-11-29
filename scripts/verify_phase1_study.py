"""Independent CPU replay of every saved endpoint and erasure branch.

Does not train or modify run artifacts. Evaluations are checked per example.
"""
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


def main():
    torch.set_num_threads(2)
    report = ROOT / "reports/phase1_study"
    manifest = read_json(report / "manifest.json")
    assert manifest["code_sha256"] == code_hash(), "Código diferente del estudio"
    records = []
    for folder in sorted((ROOT / "runs").glob("phase1v2-final-*")):
        summary, cfg_dict, saved = (read_json(folder / f"{name}.json") for name in ("summary", "config", "evaluation"))
        assert summary and cfg_dict["seed"] in manifest["final_seeds"]
        cfg = ExperimentConfig(**cfg_dict)
        assert hashlib.sha256((folder / "checkpoint.pt").read_bytes()).hexdigest() == summary["checkpoint_sha256"]
        results = []
        fast_model = None
        for phase, filename in [("baseline", "pretrain"), ("after_support", "fast"), ("reset", "reset"),
                                ("reload", "reloaded"), ("consolidate", "retained"), ("final", None)]:
            model, payload = load_model(folder / (f"checkpoint-{filename}.pt" if filename else "checkpoint.pt"), "cpu")
            if phase == "after_support":
                fast_model = model
            before = {k: v.clone() for k, v in model.state_dict().items()}
            for task, spec in specs_for(cfg).items():
                # Train/support/validation/test have distinct experiment IDs.
                test_ids = set(example_ids(spec, cfg.query_examples, "test"))
                assert not test_ids.intersection(example_ids(spec, cfg.support_examples, "support"))
                assert not test_ids.intersection(example_ids(spec, cfg.query_examples, "validation"))
                q = evaluate(model, spec, cfg.query_examples, "cpu", cfg.delay, "test")
                expected = summary[phase][task]
                assert q["accuracy"] == expected["accuracy"], (folder.name, phase, task)
                assert abs(q["loss"] - expected["loss"]) < 1e-5, (folder.name, phase, task, "loss")
                assert q["records"] == saved[f"{phase}:{task}"]["records"], (folder.name, phase, task, "records")
                results.append({"phase": phase, "task": task, "accuracy": q["accuracy"], "loss": q["loss"]})
            assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
        if summary["consolidation_erase_branches"]:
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
        records.append({"run": folder.name, "checkpoint_hash_valid": True,
                        "per_example_predictions_match": True, "evaluation_read_only": True,
                        "splits_disjoint_by_identifier": True, "erasure_branches_reproduced": True, "measurements": results})
        print(f"Verificada en CPU: {folder.name}", flush=True)
    assert len(records) == 30
    atomic_json(report / "cpu_verification.json", {"source": "real_synthetic", "verified_runs": len(records),
                "current_code_matches_study": True, "loss_tolerance": 1e-5, "runs": records})
    print("30 corridas: hashes, 540 evaluaciones y todas las ramas de borrado verificadas en CPU.")


if __name__ == "__main__":
    main()
