"""Phase 4 pre-flight diagnostics (dev seed 909, validation split only).

Run from project root:
    .\\.venv\\Scripts\\python.exe scripts\\preflight_phase4.py --device cuda
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.control import atomic_json
from arnp.phase4_diagnostics import run_phase4_preflight


def _print_g0(g0: dict) -> None:
    print("\n=== GATE G0: Dendritic Gating mup Stability (H=64, 256, 1024; seed 909, val) ===")
    print(f"Spectral pass: {g0['gate_g0_spectral_pass']} | "
          f"Conv pass: {g0['gate_g0_convergence_pass']} | "
          f"Ungated boundary pass: {g0['gate_g0_ungated_boundary_pass']} | "
          f"Oracle H0 pass: {g0['gate_g0_oracle_h0_pass']} | "
          f"OVERALL: {g0['gate_g0_pass']}")
    header = (f"{'H':>5} | {'Params DG/GRU':>17} | {'Ratio':>5} | {'rho':>5} | {'g0 E/I':>11} | "
              f"{'dRec(0/OWM)':>13} | {'dIn(0/OWM)':>13} | {'dGate(0/OWM)':>13} | {'dLog(0/OWM)':>13}")
    print(header)
    print("-" * len(header))
    for r in g0["rows"]:
        n0, n1 = r["step_norms_no_owm"], r["step_norms_owm"]
        print(
            f"{r['hidden_size']:>5} | {r['params_arnp_dg']:>8,}/{r['params_gru']:<8,} | "
            f"{r['param_ratio_dg_vs_gru']:>4.2f}x | {r['spectral_radius_mup_dg']:>5.3f} | "
            f"{r['init_gate_mean_exc']:.3f}/{r['init_gate_mean_inh']:.3f} | "
            f"{n0['rms_delta_drive_rec']:>6.4f}/{n1['rms_delta_drive_rec']:<6.4f} | "
            f"{n0['rms_delta_drive_in']:>6.4f}/{n1['rms_delta_drive_in']:<6.4f} | "
            f"{n0['rms_delta_u_gate']:>6.4f}/{n1['rms_delta_u_gate']:<6.4f} | "
            f"{n0['norm_delta_logits_out']:>6.3f}/{n1['norm_delta_logits_out']:<6.3f}"
        )
    print("\n--- Pretrain Convergence & H0 Linear Oracle (dmatch_01 -> dmatch_23) ---")
    h2 = f"{'H':>5} | {'L':>2} | {'ARNP_DG_A':>9} | {'ARNP_Ung_A':>10} | {'GRU_A':>7} | {'Oracle_B':>8} | {'H0<=65%':>7}"
    print(h2)
    print("-" * len(h2))
    for r in g0["rows"]:
        for key in ("L1", "L2"):
            p = r["pretrain"][key]
            print(
                f"{r['hidden_size']:>5} | {key:>2} | {p['arnp_dg_a_val']:>9.3f} | "
                f"{p['arnp_ungated_a_val']:>10.3f} | {p['gru_a_val']:>7.3f} | "
                f"{p['linear_oracle_b_val']:>8.3f} | {str(p['gate_oracle_le_65pct']):>7}"
            )


def _print_b41(b41: dict) -> None:
    for key, block in b41["by_delay"].items():
        sel = block["owm_selectivity"]
        cn = sel["column_norms"]
        print(f"\n=== FINE CHECK 1 (P_in & P_rec OWM Selectivity): H={b41['hidden_size']}, {key} ===")
        print(
            f"P_in: max_eig={sel['in_max_eig']:.3f}, min_eig={sel['in_min_eig']:.4f}, "
            f"eff_rank={sel['in_eff_rank']:.2f}/17 ({sel['in_rank_fraction']:.2f}) | "
            f"pass A={sel['in_pass_task_a']:.4f}, B={sel['in_pass_task_b']:.4f}, "
            f"bits0..7={sel['in_pass_bits_0_7']:.4f}, role={sel['in_pass_role']:.4f}, "
            f"cueA={sel['in_pass_task_a_cue_vec']:.4f}, cueFlipB={sel['in_pass_task_b_cue_flip_vec']:.4f}"
        )
        print(
            f"P_rec: max_eig={sel['rec_max_eig']:.3f}, eff_rank={sel['rec_eff_rank']:.2f}/{b41['hidden_size']} "
            f"({sel['rec_rank_fraction']:.3f}) | pass A={sel['rec_pass_task_a']:.4f}, B={sel['rec_pass_task_b']:.4f}"
        )
        print(
            f"ColNorms W_in: b01={cn['w_in_bits01_norm']:.3f}, b23={cn['w_in_bits23_norm']:.3f}, "
            f"b47={cn['w_in_bits47_norm']:.3f}, cue={cn['w_in_cue_norm']:.3f}, role={cn['w_in_role_norm']:.3f} | "
            f"W_gate: b01={cn['w_gate_bits01_norm']:.3f}, b23={cn['w_gate_bits23_norm']:.3f}, "
            f"nuis={cn['w_gate_nuis_norm']:.3f}, cue={cn['w_gate_cue_norm']:.3f}, role={cn['w_gate_role_norm']:.3f}"
        )

        print(f"\n=== FINE CHECK 2 (Battery 4.1 Ablations): H={b41['hidden_size']}, {key} (val) ===")
        header = (f"{'Condition':<26} | {'Params':>7} | {'A_base':>6} | {'B_sup':>6} | {'A_aftB':>6} | "
                  f"{'OOD_B':>6} | {'B_fin':>6} | {'For_B':>6} | {'CL_4':>6} | {'DaleI':>6}")
        print(header)
        print("-" * len(header))
        for cond, r in block["conditions"].items():
            di = f"{r['dale_interference_final']:.3f}" if r["dale_interference_final"] is not None else "  ---"
            print(
                f"{cond:<26} | {r['trainable_params']:>7,} | {r['a_base']:>6.3f} | "
                f"{r['b_after_support']:>6.3f} | {r['a_after_b']:>6.3f} | "
                f"{r['transfer_b_ood']:>6.3f} | {r['b_final']:>6.3f} | "
                f"{r['forgetting_b']:>6.3f} | {r['cl_mean_4']:>6.3f} | {di:>6}"
            )


def _print_b42b(b42b: dict) -> None:
    print("\n=== BATTERY 4.2B PREVIEW: H in {64, 256, 1024} x L in {1, 2, 3} (seed 909, val) ===")
    header = (f"{'H':>5} | {'L':>2} | {'DG_A':>6} | {'head_owm(B/CL)':>15} | "
              f"{'1step_owm(B/A/OOD/CL)':>25} | {'eprop_in_owm(B/A/OOD/CL)':>25}")
    print(header)
    print("-" * len(header))
    for h_str, by_l in b42b["grid"].items():
        for l_key, blk in by_l.items():
            c = blk["conditions"]
            ch = c["head_sgd_owm_dg"]
            c1 = c["arnp_dg_1step_owm"]
            ce = c["arnp_dg_eprop_in_owm"]
            print(
                f"{h_str:>5} | {l_key:>2} | {blk['pretrain_arnp_dg_a']:>6.3f} | "
                f"{ch['b_after_support']:.3f}/{ch['cl_mean_4']:.3f}     | "
                f"{c1['b_after_support']:.3f}/{c1['a_after_b']:.3f}/{c1['transfer_b_ood']:.3f}/{c1['cl_mean_4']:.3f}   | "
                f"{ce['b_after_support']:.3f}/{ce['a_after_b']:.3f}/{ce['transfer_b_ood']:.3f}/{ce['cl_mean_4']:.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 pre-flight diagnostics (seed 909, val only)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--gate-rank", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "phase4_study" / "preflight.json")
    args = parser.parse_args()

    result = run_phase4_preflight(device=args.device, seed=args.seed, gate_rank=args.gate_rank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print(f"Saved Phase 4 pre-flight to {args.output} (device={result['device']}, "
          f"seed={result['seed']}, elapsed={result['elapsed_seconds']}s, "
          f"peak_vram={result['peak_vram_mb']}MB, rss={result['rss_end_mb']}MB)")
    _print_g0(result["gate_g0_mup_gating"])
    _print_b41(result["battery_4_1_and_selectivity"])
    _print_b42b(result["battery_4_2b_preview"])


if __name__ == "__main__":
    main()
