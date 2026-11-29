"""Independent CPU replay of saved, trusted local pilot checkpoints."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import torch
import numpy as np

from arnp.runner import load_model, evaluate
from arnp.tasks import TaskSpec


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "reports/reproducibility_manifest.json").read_text(encoding="utf-8"))
    archive = root / "reports/pilot_v1_source"
    for relative, expected in manifest["source_fingerprint"]["files"].items():
        assert hashlib.sha256((archive / relative).read_bytes()).hexdigest() == expected, relative
    torch.set_num_threads(2)
    records = []
    for entry in manifest["runs"]:
        folder = root / "runs" / entry["run_id"]
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        cfg = entry["config"]
        assert json.loads((folder / "config.json").read_text()) == cfg
        assert hashlib.sha256((folder / "checkpoint.pt").read_bytes()).hexdigest() == summary["checkpoint_sha256"]
        with np.load(folder / "snapshot-fast.npz", allow_pickle=False) as snap:
            for key in snap.files:
                assert np.isfinite(snap[key]).all(), key
        model, _ = load_model(folder / "checkpoint-retained.pt", "cpu")
        replay = {}
        for name, context in [("retention", "source"), ("transfer", "transfer")]:
            q = evaluate(model, TaskSpec(rule=cfg["target_rule"], context=context, seed=cfg["seed"] + 1000),
                         cfg["query_examples"], "cpu", cfg["delay"], split="test")
            assert q["accuracy"] == summary[name], (entry["run_id"], name, q["accuracy"], summary[name])
            replay[name] = q["accuracy"]
        records.append({"run_id": entry["run_id"], "checkpoint_sha256_valid": True,
                        "cpu_replay_matches_saved_evaluation": True, **replay})
    result = {"verified_utc": datetime.now(timezone.utc).isoformat(), "source": "real_synthetic",
              "archived_source_matches_manifest": True, "current_source_matches_manifest": False,
              "verified_runs": len(records), "runs": records}
    (root / "reports/audit_phase1/pilot_reverification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Verified source hashes, checkpoint hashes and exact CPU accuracy replay for {len(records)} runs.")


if __name__ == "__main__":
    main()
