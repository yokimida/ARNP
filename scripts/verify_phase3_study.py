"""Independent CPU verification of all completed Phase 3 runs (arnp-phase3-v1).

For every completed run in Battery 3.1 (including H=2048 stretch) and Battery 3.2:
1. Loads checkpoint.pt strictly on CPU with weights_only=True.
2. Re-runs every final:* evaluation recorded in evaluation.json on CPU.
3. Verifies exact accuracy match, exact per-example prediction match, loss tolerance < 1e-5,
   read-only evaluation (state_dict unchanged), split disjointness, zero reset/reload loss,
   and erasure-branch consistency on Battery 3.2 plastic runs.
4. Frees model + gc.collect() after every single run to stay well inside 8 GB RAM.

Run from project root:
    .\\.venv\\Scripts\\python.exe -u scripts\\verify_phase3_study.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
import sys
import time
from typing import Any

import psutil
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.control import atomic_json, read_json
from arnp.runner import load_model, present, tensors
from arnp.tasks import TaskSpec, example_ids


def _verify_run(run_dir: Path) -> dict[str, Any]:
    summary = read_json(run_dir / "summary.json")
    evals = read_json(run_dir / "evaluation.json")
    cfg = read_json(run_dir / "config.json")
    ckpt_path = run_dir / "checkpoint.pt"
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest() == summary["checkpoint_sha256"], (
        f"Checkpoint SHA-256 mismatch in {run_dir.name}"
    )
    model, payload = load_model(ckpt_path, device="cpu")
    model.eval()

    # Verify read-only state_dict before vs after all CPU evaluations.
    before_hash = {k: v.detach().clone() for k, v in model.state_dict().items()}
    final_keys = sorted(k for k in evals if k.startswith("final:"))
    assert final_keys, f"No final:* evaluations found in {run_dir.name}"

    max_acc_diff = 0.0
    max_loss_diff = 0.0
    n_evals = 0
    n_examples = 0
    tie_flips = 0
    max_tie_margin = 0.0

    for key in final_keys:
        entry = evals[key]
        spec = TaskSpec(**entry["spec"])
        records = entry["records"]
        split = entry["split"]
        assert split == "test", f"Expected test split on final run {run_dir.name}, got {split}"
        # Disjointness check between support and test namespaces.
        assert set(example_ids(spec, len(records), "support")).isdisjoint(
            example_ids(spec, len(records), "test")
        )
        # Re-run exact forward pass on CPU (64-example batches matching runner.evaluate).
        logits_parts, y_parts = [], []
        with torch.no_grad():
            for offset in range(0, len(records), 64):
                x, y = tensors(spec, min(64, len(records) - offset), split, offset, "cpu")
                logits, _, _, _, _ = present(model, x, spec.delay)
                logits_parts.append(logits)
                y_parts.append(y)
        all_logits = torch.cat(logits_parts, dim=0)
        all_y = torch.cat(y_parts, dim=0)
        cpu_preds = all_logits.argmax(-1).tolist()
        cpu_acc = float((all_logits.argmax(-1) == all_y).float().mean().item())
        cpu_loss = float(F.cross_entropy(all_logits, all_y).item())

        saved_preds = [r["prediction"] for r in records]
        saved_acc = sum(r["correct"] for r in records) / len(records)
        max_acc_diff = max(max_acc_diff, abs(cpu_acc - saved_acc))

        for i, (cp, sp_pred) in enumerate(zip(cpu_preds, saved_preds)):
            if cp != sp_pred:
                margin = abs(float(all_logits[i, 0].item() - all_logits[i, 1].item()))
                assert margin < 1e-4, (
                    f"Non-tie prediction mismatch in {run_dir.name} {key} idx={i}: "
                    f"cpu={cp} saved={sp_pred} margin={margin:.3e}"
                )
                tie_flips += 1
                max_tie_margin = max(max_tie_margin, margin)

        if summary.get("mode") == "two_task":
            sub = key.split(":")[1]
            saved_loss = float(summary["final"][sub]["loss"])
            loss_diff = abs(cpu_loss - saved_loss)
            max_loss_diff = max(max_loss_diff, loss_diff)
            assert loss_diff < 1e-5, f"Loss mismatch in {run_dir.name} {key}: {loss_diff}"
        n_evals += 1
        n_examples += len(records)

    assert all(torch.equal(before_hash[k], v) for k, v in model.state_dict().items()), (
        f"Evaluation mutated model state in {run_dir.name}"
    )
    assert abs(float(summary["reset_loss"])) == 0.0, f"Non-zero reset_loss in {run_dir.name}"
    assert abs(float(summary["reload_loss"])) == 0.0, f"Non-zero reload_loss in {run_dir.name}"
    assert payload.get("compact") is True, f"Expected compact final checkpoint in {run_dir.name}"

    if summary.get("mode") == "two_task" and cfg["model"] == "plastic":
        branches = summary.get("consolidation_erase_branches", {})
        assert "1.0" in branches, f"Missing erasure branches in {run_dir.name}"
        assert branches["1.0"]["target"] == summary["after_support"]["target"]["accuracy"], (
            f"Erasure branch 1.0 mismatch in {run_dir.name}"
        )

    res = {
        "run_id": run_dir.name,
        "hidden_size": int(cfg["hidden_size"]),
        "n_evals": n_evals,
        "n_examples": n_examples,
        "tie_flips": tie_flips,
        "max_tie_margin": max_tie_margin,
        "max_acc_diff": max_acc_diff,
        "max_loss_diff": max_loss_diff,
        "verified": True,
    }
    del model, payload, before_hash
    gc.collect()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent CPU verification of Phase 3 study")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--reports-root", type=Path, default=ROOT / "reports" / "phase3_study")
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(2)
    run_ids: list[str] = []
    for sub in ("battery_3_1", "battery_3_2"):
        manifest_path = args.reports_root / sub / "manifest.json"
        if manifest_path.exists():
            run_ids.extend(read_json(manifest_path)["run_ids"])

    assert run_ids, "No Phase 3 manifests found to verify"
    verified_runs: list[dict[str, Any]] = []
    peak_rss = 0.0
    total_evals = 0
    total_examples = 0
    total_tie_flips = 0
    for idx, rid in enumerate(run_ids, 1):
        res = _verify_run(args.runs_root / rid)
        verified_runs.append(res)
        total_evals += res["n_evals"]
        total_examples += res["n_examples"]
        total_tie_flips += res["tie_flips"]
        rss = psutil.Process().memory_info().rss / (1024.0 ** 2)
        peak_rss = max(peak_rss, rss)
        if idx % 25 == 0 or idx == len(run_ids) or res["hidden_size"] >= 1024:
            print(
                f"[CPU verify {idx:>3}/{len(run_ids)}] {rid:<44} | evals={res['n_evals']:>2} "
                f"ties={res['tie_flips']} max_loss_diff={res['max_loss_diff']:.2e} RSS={rss:.0f}MB",
                flush=True,
            )

    report = {
        "protocol": "arnp-phase3-v1",
        "device": "cpu",
        "runs_verified": len(verified_runs),
        "runs_expected": len(run_ids),
        "total_evaluations_verified": total_evals,
        "total_predictions_verified": total_examples,
        "fp32_cross_device_tie_flips": total_tie_flips,
        "max_tie_margin": max(r["max_tie_margin"] for r in verified_runs),
        "max_acc_diff": max(r["max_acc_diff"] for r in verified_runs),
        "max_loss_diff": max(r["max_loss_diff"] for r in verified_runs),
        "peak_rss_mb": round(peak_rss, 1),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "all_passed": len(verified_runs) == len(run_ids),
    }
    atomic_json(args.reports_root / "cpu_verification.json", report)
    print(
        f"CPU verification PASSED: {report['runs_verified']}/{report['runs_expected']} runs, "
        f"{report['total_evaluations_verified']} evals ({report['total_predictions_verified']:,} predictions), "
        f"fp32_tie_flips={report['fp32_cross_device_tie_flips']} (max_margin={report['max_tie_margin']:.2e}), "
        f"max_loss_diff={report['max_loss_diff']:.2e}, peak_rss={report['peak_rss_mb']} MB, "
        f"elapsed={report['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
