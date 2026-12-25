"""Phase 3 pre-flight diagnostics and hardware benchmark (dev seed 909, validation split only).

Run from project root:
    .\\.venv\\Scripts\\python.exe scripts\\preflight_phase3.py --device cuda
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.control import atomic_json
from arnp.phase3_diagnostics import run_phase3_preflight


def _print_g0(g0: dict) -> None:
    print("\n=== GATE G0: mup Width Stability (H=64..1024, seed 909, validation) ===")
    print(f"Spectral pass: {g0['gate_g0_spectral_pass']} | "
          f"Conv pass: {g0['gate_g0_convergence_pass']} | "
          f"OWM inv pass: {g0['gate_g0_owm_invariance_pass']} "
          f"(out eig ratio={g0['owm_out_max_eig_ratio']:.2f}x, rec={g0['owm_rec_max_eig_ratio']:.2f}x)")
    header = (f"{'H':>5} | {'rho_leg':>7} | {'rho_mup':>7} | {'ARNP_T1':>7} | {'GRU_T1':>7} | "
              f"{'l1_out':>6} | {'l1_rec':>6} | {'dRec(0/OWM)':>13} | {'dIn(0/OWM)':>13} | {'dLog(0/OWM)':>13}")
    print(header)
    print("-" * len(header))
    for r in g0["rows"]:
        n0, n1 = r["step_norms_no_owm"], r["step_norms_owm"]
        print(
            f"{r['hidden_size']:>5} | {r['spectral_radius_legacy']:>7.3f} | {r['spectral_radius_mup']:>7.3f} | "
            f"{r['arnp_xor8_01_val_acc']:>7.3f} | {r['gru_xor8_01_val_acc']:>7.3f} | "
            f"{r['owm_out_max_eig']:>6.2f} | {r['owm_rec_max_eig']:>6.2f} | "
            f"{n0['rms_delta_drive_rec']:>6.4f}/{n1['rms_delta_drive_rec']:<6.4f} | "
            f"{n0['rms_delta_drive_in']:>6.4f}/{n1['rms_delta_drive_in']:<6.4f} | "
            f"{n0['norm_delta_logits_out']:>6.3f}/{n1['norm_delta_logits_out']:<6.3f}"
        )


def _print_b31(b31: dict) -> None:
    print("\n=== BATTERY 3.1 PRE-FLIGHT: seq_xor8 (K=8 sequential tasks, validation) ===")
    header = (f"{'H':>5} | {'Condition':<14} | {'Final8':>7} | {'Acq(2-8)':>8} | {'K85':>3} | "
              f"{'Forget':>7} | {'rOut/H':>6} | {'rRec/H':>6} | {'DaleInt':>7}")
    print(header)
    print("-" * len(header))
    for h_str, block in b31["by_width"].items():
        for cond, r in block["conditions"].items():
            ro = f"{r['out_rank_fraction']:.3f}" if r["out_rank_fraction"] is not None else "  ---"
            rr = f"{r['rec_rank_fraction']:.3f}" if r["rec_rank_fraction"] is not None else "  ---"
            di = f"{r['dale_interference_final']:.3f}" if r["dale_interference_final"] is not None else "  ---"
            print(
                f"{h_str:>5} | {cond:<14} | {r['final_mean_accuracy']:>7.3f} | "
                f"{r['mean_acquisition_accuracy']:>8.3f} | {r['k85_retained']:>3} | "
                f"{r['mean_forgetting']:>7.3f} | {ro:>6} | {rr:>6} | {di:>7}"
            )


def _print_b32(b32: dict) -> None:
    for name, cand in b32["candidates"].items():
        print(f"\n=== BATTERY 3.2 CANDIDATE: {name} ({cand['rule_a']} -> {cand['rule_b']}, delay={cand['delay']}) ===")
        header = (f"{'H':>5} | {'ARNP_A':>6} | {'GRU_A':>6} | {'Oracle_B':>8} | "
                  f"{'head_owm(B/A)':>13} | {'no_owm(B/A)':>13} | {'full_owm(B/A)':>13} | {'gru_sgd(B/A)':>13}")
        print(header)
        print("-" * len(header))
        for h_str, blk in cand["by_width"].items():
            c = blk["conditions"]
            print(
                f"{h_str:>5} | {blk['arnp_task_a_val_acc']:>6.3f} | {blk['gru_task_a_val_acc']:>6.3f} | "
                f"{blk['linear_oracle_task_b_val_acc']:>8.3f} | "
                f"{c['head_sgd_owm']['task_b_val_acc']:.3f}/{c['head_sgd_owm']['task_a_after_b_val_acc']:.3f}   | "
                f"{c['arnp_full_no_owm']['task_b_val_acc']:.3f}/{c['arnp_full_no_owm']['task_a_after_b_val_acc']:.3f}   | "
                f"{c['arnp_full_owm']['task_b_val_acc']:.3f}/{c['arnp_full_owm']['task_a_after_b_val_acc']:.3f}   | "
                f"{c['gru_sgd']['task_b_val_acc']:.3f}/{c['gru_sgd']['task_a_after_b_val_acc']:.3f}"
            )


def _print_hw(hw: list[dict]) -> None:
    print("\n=== HARDWARE BENCHMARK (H=64..2048) ===")
    header = (f"{'H':>5} | {'Params':>9} | {'Ckpt0/OWM MB':>13} | {'Step ms':>7} | "
              f"{'Chol ms':>8} | {'eigh ms':>8} | {'Spdup':>5} | {'MaxDiff':>9} | "
              f"{'VRAM MB':>8} | {'RSS bef/chol/eigh/end MB':>26}")
    print(header)
    print("-" * len(header))
    for r in hw:
        print(
            f"{r['hidden_size']:>5} | {r['parameters']:>9,} | "
            f"{r['ckpt_no_owm_mb']:>6.2f}/{r['ckpt_owm_compact_mb']:<6.2f} | "
            f"{r['online_step_ms_b32_t4']:>7.2f} | {r['cholesky_ms']:>8.2f} | "
            f"{r['eigh_ms']:>8.2f} | {r['cholesky_speedup']:>5.1f}x | "
            f"{r['cholesky_vs_eigh_max_abs_diff']:>9.2e} | {r['peak_vram_mb']:>8.1f} | "
            f"{r['rss_before_mb']:.0f}/{r['rss_after_chol_mb']:.0f}/{r['rss_after_eigh_mb']:.0f}/{r['rss_after_cleanup_mb']:.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 pre-flight diagnostics (seed 909, val only)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "phase3_study" / "preflight.json")
    args = parser.parse_args()

    result = run_phase3_preflight(device=args.device, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print(f"Saved Phase 3 pre-flight to {args.output} (device={result['device']}, "
          f"seed={result['seed']}, elapsed={result['elapsed_seconds']}s)")
    _print_g0(result["gate_g0_mup_stability"])
    _print_b31(result["battery_3_1_seq_xor8"])
    _print_b32(result["battery_3_2_delayed_temporal"])
    _print_hw(result["hardware_benchmark"])


if __name__ == "__main__":
    main()
