"""Pre-flight diagnostics for Phase 2 (dev seed 909, validation split only).

Checks:
1. H0 gate: offline L2 logistic linear oracle ceiling on frozen h_2^(0) for match_23 <= 65%.
2. Spectral effective rank of normalized S_out_cons (65x65 with bias) and S_rec_cons (64x64)
   after pretraining match_01 (Battery 2.2) and bit0 (Battery 2.1).
3. Subspace selectivity rho_B(gamma) / rho_A(gamma) across gamma in {10, 50, 200}.

Run from project root: .venv\\Scripts\\python scripts/preflight_phase2.py --device auto
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.control import atomic_json
from arnp.phase2_diagnostics import run_preflight


def _print_section(title: str, data: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"Pretrain {data['source_rule']} val acc: {data['source_val_accuracy_after_pretrain']:.4f} "
          f"(steps={data['train_steps']}, batch={data['batch_size']}, delay={data['delay']})")
    print(f"Target {data['target_rule']} val acc before adapt: {data['target_val_accuracy_before_adapt']:.4f}")
    if "target_linear_oracle" in data:
        oracle = data["target_linear_oracle"]
        gate = "PASS (<=65%)" if data["gate_h0_oracle_le_65pct"] else "FAIL (>65%)"
        print(f"Linear oracle {data['target_rule']} (4096 train -> 512 val): "
              f"val={oracle['val_accuracy']:.4f}, train={oracle['train_accuracy']:.4f}, "
              f"best_l2={oracle['best_l2']} -> Gate H0: {gate}")
    for label, key_spec, key_sel in [
        ("S_out_cons [h_T, 1] (65x65)", "owm_out_spectrum", "owm_out_selectivity"),
        ("S_rec_cons h_{T-1} (64x64)", "owm_rec_spectrum", "owm_rec_selectivity"),
    ]:
        sp = data[key_spec]
        print(f"  {label}: trace={sp['trace']:.3f}, r_PR={sp['participation_ratio']:.2f}, "
              f"r_eff={sp['effective_rank']:.2f}, k95={sp['k95']} (free={sp['free_dims_95']}), "
              f"k99={sp['k99']} (free={sp['free_dims_99']})")
        for g, sel in data[key_sel].items():
            print(f"    gamma={g:>5}: raw rho_A={sel['raw_rho_a']:.4f}, rho_B={sel['raw_rho_b']:.4f} "
                  f"(sel={sel['raw_selectivity']:.2f}x) | "
                  f"var rho_A={sel['var_rho_a']:.4f}, rho_B={sel['var_rho_b']:.4f} "
                  f"(sel={sel['var_selectivity']:.2f}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 pre-flight diagnostics (seed 909, val only)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--static-train-steps", type=int, default=80)
    parser.add_argument("--temporal-train-steps", type=int, default=200)
    parser.add_argument("--temporal-delay", type=int, default=0)
    parser.add_argument("--oracle-train", type=int, default=4096)
    parser.add_argument("--val-count", type=int, default=512)
    parser.add_argument("--cov-samples", type=int, default=256)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "phase2_study" / "preflight.json")
    args = parser.parse_args()

    result = run_preflight(
        device=args.device,
        seed=args.seed,
        hidden_size=args.hidden_size,
        static_train_steps=args.static_train_steps,
        temporal_train_steps=args.temporal_train_steps,
        temporal_delay=args.temporal_delay,
        oracle_train=args.oracle_train,
        val_count=args.val_count,
        cov_samples=args.cov_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print(f"Saved pre-flight diagnostics to {args.output} (device={result['device']}, seed={result['seed']})")
    _print_section("Battery 2.1 (bit0 -> bit1)", result["battery_2_1_bit0_to_bit1"])
    _print_section("Battery 2.2 (match_01 -> match_23)", result["battery_2_2_match01_to_match23"])


if __name__ == "__main__":
    main()
