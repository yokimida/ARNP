"""Phase 2 approved study: Battery 2.1 (bit0->bit1->bit0) and Battery 2.2 (match_01->match_23->match_01).

Hyperparameters are selected ONLY on dev seed 909 using validation split, then
locked across five unseen final seeds [101, 211, 307, 401, 503]. Never modifies
Phase 1 sealed artifacts (runs/phase1v2-* or reports/phase1_study/).

Run from project root:
  .venv\\Scripts\\python scripts/run_phase2_study.py --device cuda --battery all
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arnp.config import ExperimentConfig
from arnp.control import RUNS_ROOT, atomic_json, list_runs, read_json, worker_lock
from arnp.phase2_reporting import generate_all
from arnp.runner import run_experiment
from arnp.study_runner import PROTOCOL_V3, code_hash

FINAL_SEEDS = [101, 211, 307, 401, 503]
DEV_SEED = 909
REPORT = ROOT / "reports" / "phase2_study"


def _run_one(prefix: str, label: str, cfg: ExperimentConfig, code_sha: str) -> dict:
    folder = RUNS_ROOT / f"{prefix}-{cfg.study_role}-{label}-s{cfg.seed}"
    old = read_json(folder / "summary.json")
    if old:
        if read_json(folder / "config.json") != cfg.to_dict() or read_json(folder / "metadata.json").get("code_sha256") != code_sha:
            raise RuntimeError(f"Procedencia incompatible en {folder.name}")
        print(f"Ya completada: {folder.name}", flush=True)
        return old
    print(f"Ejecutando {folder.name} (model={cfg.model}, owm={cfg.owm_gamma}, plr={cfg.plastic_lr}, "
          f"rlr={cfg.recurrent_lr}, ilr={cfg.input_lr}, olr={cfg.online_learning_rate})", flush=True)
    atomic_json(folder / "command.json", {"action": "run"})
    result = run_experiment(cfg, folder, resume=(folder / "checkpoint.pt").exists())
    if read_json(folder / "status.json").get("status") != "completed":
        print("Estudio detenido por comando. Volvé a ejecutar este script para continuar.", flush=True)
        raise SystemExit(0)
    print(f"  -> after_support(target={result['after_support']['target']['accuracy']:.3f}, "
          f"source={result['after_support']['source']['accuracy']:.3f}) | "
          f"final(target={result['final']['target']['accuracy']:.3f}, "
          f"source={result['final']['source']['accuracy']:.3f}) | "
          f"cl_mean={result['cl_mean_accuracy']:.3f}", flush=True)
    return result


def run_battery_2_1(device: str, code_sha: str) -> None:
    prefix = "phase2v1-b21"
    out_dir = REPORT / "battery_2_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": PROTOCOL_V3, "battery": "2.1", "prefix": prefix,
        "code_sha256": code_sha, "device": device,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "development_seed": DEV_SEED, "final_seeds": FINAL_SEEDS,
        "rule": "bit0", "target_rule": "bit1",
        "train_steps": 80, "batch_size": 32, "learning_rate": 0.003,
        "support_examples": 64, "online_batch_size": 1, "query_examples": 256,
        "consolidation_rate": 1.0, "replay_buffer_size": 256,
        "conditions": ["head_sgd", "head_sgd_owm", "arnp_no_owm", "arnp_owm", "gru60_sgd", "gru60_replay"],
        "selection_no_owm": "Highest after_support target validation accuracy on seed 909; ties favor smaller lr.",
        "selection_protected": "Highest continual-learning validation mean (after_support target/source + final target/source) on seed 909.",
    }
    mpath = out_dir / "manifest.json"
    if mpath.exists() and read_json(mpath) != manifest:
        raise RuntimeError("Cambió el protocolo/código para Batería 2.1.")
    atomic_json(mpath, manifest)

    base = ExperimentConfig(
        protocol_version=3, hidden_size=64, rule="bit0", target_rule="bit1",
        train_steps=80, batch_size=32, learning_rate=0.003,
        support_examples=64, online_batch_size=1, query_examples=256,
        consolidation_rate=1.0, checkpoint_every=16, device=device,
        recurrent_rule="error_3factor", recurrent_plasticity=True, input_plasticity=False,
    )
    dev = replace(base, seed=DEV_SEED, study_role="development")
    scores = []
    selected: dict[str, dict] = {}

    # 1) Tune arnp_no_owm (shared plastic_lr with head_sgd)
    cands = []
    for plr in (0.12, 0.48):
        cfg = replace(dev, plastic_lr=plr, recurrent_lr=0.12, online_learning_rate=plr, owm_gamma=0.0)
        res = _run_one(prefix, f"arnp_no_owm-plr{plr}", cfg, code_sha)
        sc = res["after_support"]["target"]["accuracy"]
        scores.append({"family": "arnp_no_owm", "params": {"plr": plr, "rlr": 0.12}, "score": sc})
        cands.append((sc, -plr, {"plr": plr, "rlr": 0.12}))
    selected["arnp_no_owm"] = max(cands)[2]

    # 2) Tune arnp_owm (shared gamma & plastic_lr with head_sgd_owm)
    cands = []
    for gamma, plr in ((50.0, 0.48), (50.0, 1.0), (200.0, 0.48), (200.0, 1.0), (200.0, 2.0)):
        cfg = replace(dev, plastic_lr=plr, recurrent_lr=0.12, online_learning_rate=plr, owm_gamma=gamma)
        res = _run_one(prefix, f"arnp_owm-g{int(gamma)}-plr{plr}", cfg, code_sha)
        sc = res["cl_mean_accuracy"]
        scores.append({"family": "arnp_owm", "params": {"gamma": gamma, "plr": plr, "rlr": 0.12}, "score": sc})
        cands.append((sc, -plr, -gamma, {"gamma": gamma, "plr": plr, "rlr": 0.12}))
    selected["arnp_owm"] = max(cands)[3]

    # 3) Tune gru60_sgd
    cands = []
    for olr in (0.01, 0.03, 0.1):
        cfg = replace(dev, model="sgd", hidden_size=60, online_learning_rate=olr, owm_gamma=0.0, replay_buffer_size=0)
        res = _run_one(prefix, f"gru60_sgd-lr{olr}", cfg, code_sha)
        sc = res["after_support"]["target"]["accuracy"]
        scores.append({"family": "gru60_sgd", "params": {"olr": olr}, "score": sc})
        cands.append((sc, -olr, {"olr": olr}))
    selected["gru60_sgd"] = max(cands)[2]

    # 4) Tune gru60_replay (fixed pretrain/support buffer, equal 64 updates)
    cands = []
    for olr in (0.01, 0.03, 0.1):
        cfg = replace(dev, model="sgd", hidden_size=60, online_learning_rate=olr, owm_gamma=0.0, replay_buffer_size=256)
        res = _run_one(prefix, f"gru60_replay-lr{olr}", cfg, code_sha)
        sc = res["cl_mean_accuracy"]
        scores.append({"family": "gru60_replay", "params": {"olr": olr}, "score": sc})
        cands.append((sc, -olr, {"olr": olr}))
    selected["gru60_replay"] = max(cands)[2]

    atomic_json(out_dir / "tuning.json", {
        "selection_locked_before_final_runs": True, "development_seed": DEV_SEED,
        "scores": scores, "selected": selected,
    })

    # Final locked 5 seeds x 6 conditions = 30 runs
    p_no = selected["arnp_no_owm"]
    p_ow = selected["arnp_owm"]
    for seed in FINAL_SEEDS:
        fbase = replace(base, seed=seed, study_role="final")
        conds = {
            "head_sgd": replace(fbase, model="head_sgd", recurrent_plasticity=False,
                                plastic_lr=p_no["plr"], online_learning_rate=p_no["plr"], owm_gamma=0.0),
            "head_sgd_owm": replace(fbase, model="head_sgd", recurrent_plasticity=False,
                                    plastic_lr=p_ow["plr"], online_learning_rate=p_ow["plr"], owm_gamma=p_ow["gamma"]),
            "arnp_no_owm": replace(fbase, plastic_lr=p_no["plr"], recurrent_lr=p_no["rlr"],
                                   online_learning_rate=p_no["plr"], owm_gamma=0.0),
            "arnp_owm": replace(fbase, plastic_lr=p_ow["plr"], recurrent_lr=p_ow["rlr"],
                                online_learning_rate=p_ow["plr"], owm_gamma=p_ow["gamma"]),
            "gru60_sgd": replace(fbase, model="sgd", hidden_size=60,
                                 online_learning_rate=selected["gru60_sgd"]["olr"], owm_gamma=0.0, replay_buffer_size=0),
            "gru60_replay": replace(fbase, model="sgd", hidden_size=60,
                                    online_learning_rate=selected["gru60_replay"]["olr"], owm_gamma=0.0, replay_buffer_size=256),
        }
        for label, cfg in conds.items():
            _run_one(prefix, label, cfg, code_sha)


def run_battery_2_2(device: str, code_sha: str) -> None:
    prefix = "phase2v1-b22"
    out_dir = REPORT / "battery_2_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": PROTOCOL_V3, "battery": "2.2", "prefix": prefix,
        "code_sha256": code_sha, "device": device,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "development_seed": DEV_SEED, "final_seeds": FINAL_SEEDS,
        "rule": "match_01", "target_rule": "match_23", "task_layout": "d4_3cue",
        "train_steps": 200, "batch_size": 32, "learning_rate": 0.005, "normalize_input_columns": True,
        "support_examples": 128, "online_batch_size": 32, "online_examples_per_phase": 4096,
        "query_examples": 256, "consolidation_rate": 1.0, "replay_buffer_size": 512,
        "conditions": [
            "head_sgd", "head_sgd_owm", "arnp_rec_only", "arnp_in_only",
            "arnp_full_no_owm", "arnp_full_owm", "gru60_sgd", "gru60_replay",
        ],
        "selection_no_owm": "Highest after_support target validation accuracy on seed 909; ties favor smaller lr.",
        "selection_protected": "Highest continual-learning validation mean (after_support target/source + final target/source) on seed 909.",
    }
    mpath = out_dir / "manifest.json"
    if mpath.exists() and read_json(mpath) != manifest:
        raise RuntimeError("Cambió el protocolo/código para Batería 2.2.")
    atomic_json(mpath, manifest)

    base = ExperimentConfig(
        protocol_version=3, hidden_size=64, rule="match_01", target_rule="match_23",
        train_steps=200, batch_size=32, learning_rate=0.005, normalize_input_columns=True,
        support_examples=128, online_batch_size=32, query_examples=256,
        consolidation_rate=1.0, checkpoint_every=32, device=device,
        recurrent_rule="error_3factor",
    )
    dev = replace(base, seed=DEV_SEED, study_role="development")
    scores = []
    selected: dict[str, dict] = {}

    # 1) head_sgd
    cands = []
    for olr in (0.2, 0.5, 1.0):
        cfg = replace(dev, model="head_sgd", recurrent_plasticity=False, input_plasticity=False,
                      plastic_lr=olr, online_learning_rate=olr, owm_gamma=0.0)
        res = _run_one(prefix, f"head_sgd-lr{olr}", cfg, code_sha)
        sc = res["after_support"]["target"]["accuracy"]
        scores.append({"family": "head_sgd", "params": {"olr": olr}, "score": sc})
        cands.append((sc, -olr, {"olr": olr}))
    selected["head_sgd"] = max(cands)[2]

    # 2) head_sgd_owm
    cands = []
    for gamma, olr in ((50.0, 0.5), (200.0, 0.5)):
        cfg = replace(dev, model="head_sgd", recurrent_plasticity=False, input_plasticity=False,
                      plastic_lr=olr, online_learning_rate=olr, owm_gamma=gamma)
        res = _run_one(prefix, f"head_sgd_owm-g{int(gamma)}-lr{olr}", cfg, code_sha)
        sc = res["cl_mean_accuracy"]
        scores.append({"family": "head_sgd_owm", "params": {"gamma": gamma, "olr": olr}, "score": sc})
        cands.append((sc, -olr, -gamma, {"gamma": gamma, "olr": olr}))
    selected["head_sgd_owm"] = max(cands)[3]

    # 3) arnp_rec_only (recurrent_plasticity=True, input_plasticity=False, no OWM)
    cands = []
    for plr, rlr in ((0.4, 4.0), (0.6, 8.0), (0.6, 12.0)):
        cfg = replace(dev, recurrent_plasticity=True, input_plasticity=False,
                      plastic_lr=plr, recurrent_lr=rlr, input_lr=0.0, online_learning_rate=plr, owm_gamma=0.0)
        res = _run_one(prefix, f"arnp_rec_only-plr{plr}-rlr{rlr}", cfg, code_sha)
        sc = res["after_support"]["target"]["accuracy"]
        scores.append({"family": "arnp_rec_only", "params": {"plr": plr, "rlr": rlr}, "score": sc})
        cands.append((sc, -rlr, -plr, {"plr": plr, "rlr": rlr}))
    selected["arnp_rec_only"] = max(cands)[3]

    # 4) arnp_in_only (recurrent_plasticity=False, input_plasticity=True, no OWM)
    cands = []
    for plr, ilr in ((0.15, 0.3), (0.3, 1.0), (0.6, 2.0)):
        cfg = replace(dev, recurrent_plasticity=False, input_plasticity=True,
                      plastic_lr=plr, recurrent_lr=0.0, input_lr=ilr, online_learning_rate=plr, owm_gamma=0.0)
        res = _run_one(prefix, f"arnp_in_only-plr{plr}-ilr{ilr}", cfg, code_sha)
        sc = res["after_support"]["target"]["accuracy"]
        scores.append({"family": "arnp_in_only", "params": {"plr": plr, "ilr": ilr}, "score": sc})
        cands.append((sc, -ilr, -plr, {"plr": plr, "ilr": ilr}))
    selected["arnp_in_only"] = max(cands)[3]

    # 5) arnp_full_no_owm (recurrent + input plasticity, no OWM)
    cands = []
    for plr, rlr, ilr in ((0.15, 1.0, 0.3), (0.25, 2.5, 0.5), (0.4, 2.5, 1.0)):
        cfg = replace(dev, recurrent_plasticity=True, input_plasticity=True,
                      plastic_lr=plr, recurrent_lr=rlr, input_lr=ilr, online_learning_rate=plr, owm_gamma=0.0)
        res = _run_one(prefix, f"arnp_full_no_owm-plr{plr}-rlr{rlr}-ilr{ilr}", cfg, code_sha)
        sc = res["after_support"]["target"]["accuracy"]
        scores.append({"family": "arnp_full_no_owm", "params": {"plr": plr, "rlr": rlr, "ilr": ilr}, "score": sc})
        cands.append((sc, -ilr, -rlr, -plr, {"plr": plr, "rlr": rlr, "ilr": ilr}))
    selected["arnp_full_no_owm"] = max(cands)[4]

    # 6) arnp_full_owm (3-layer OWM: out 65x65 + rec 64x64 + in 13x13)
    cands = []
    for gamma, plr, rlr, ilr in (
        (50.0, 0.6, 2.5, 0.5),
        (50.0, 0.6, 6.0, 1.5),
        (200.0, 0.6, 2.5, 0.5),
        (200.0, 0.6, 6.0, 1.5),
    ):
        cfg = replace(dev, recurrent_plasticity=True, input_plasticity=True,
                      plastic_lr=plr, recurrent_lr=rlr, input_lr=ilr, online_learning_rate=plr, owm_gamma=gamma)
        res = _run_one(prefix, f"arnp_full_owm-g{int(gamma)}-rlr{rlr}-ilr{ilr}", cfg, code_sha)
        sc = res["cl_mean_accuracy"]
        scores.append({"family": "arnp_full_owm", "params": {"gamma": gamma, "plr": plr, "rlr": rlr, "ilr": ilr}, "score": sc})
        cands.append((sc, -ilr, -rlr, -gamma, {"gamma": gamma, "plr": plr, "rlr": rlr, "ilr": ilr}))
    selected["arnp_full_owm"] = max(cands)[4]

    # 7) gru60_sgd
    cands = []
    for olr in (0.05, 0.15, 0.3):
        cfg = replace(dev, model="sgd", hidden_size=60, online_learning_rate=olr, owm_gamma=0.0, replay_buffer_size=0)
        res = _run_one(prefix, f"gru60_sgd-lr{olr}", cfg, code_sha)
        sc = res["after_support"]["target"]["accuracy"]
        scores.append({"family": "gru60_sgd", "params": {"olr": olr}, "score": sc})
        cands.append((sc, -olr, {"olr": olr}))
    selected["gru60_sgd"] = max(cands)[2]

    # 8) gru60_replay (fixed pretrain/support buffer of 512 seen examples, equal 128 B=32 updates)
    cands = []
    for olr in (0.05, 0.15, 0.3):
        cfg = replace(dev, model="sgd", hidden_size=60, online_learning_rate=olr, owm_gamma=0.0, replay_buffer_size=512)
        res = _run_one(prefix, f"gru60_replay-lr{olr}", cfg, code_sha)
        sc = res["cl_mean_accuracy"]
        scores.append({"family": "gru60_replay", "params": {"olr": olr}, "score": sc})
        cands.append((sc, -olr, {"olr": olr}))
    selected["gru60_replay"] = max(cands)[2]

    atomic_json(out_dir / "tuning.json", {
        "selection_locked_before_final_runs": True, "development_seed": DEV_SEED,
        "scores": scores, "selected": selected,
    })

    # Final locked 5 seeds x 8 conditions = 40 runs
    for seed in FINAL_SEEDS:
        fbase = replace(base, seed=seed, study_role="final")
        p_hs = selected["head_sgd"]
        p_ho = selected["head_sgd_owm"]
        p_rc = selected["arnp_rec_only"]
        p_in = selected["arnp_in_only"]
        p_fn = selected["arnp_full_no_owm"]
        p_fo = selected["arnp_full_owm"]
        conds = {
            "head_sgd": replace(fbase, model="head_sgd", recurrent_plasticity=False, input_plasticity=False,
                                plastic_lr=p_hs["olr"], online_learning_rate=p_hs["olr"], owm_gamma=0.0),
            "head_sgd_owm": replace(fbase, model="head_sgd", recurrent_plasticity=False, input_plasticity=False,
                                    plastic_lr=p_ho["olr"], online_learning_rate=p_ho["olr"], owm_gamma=p_ho["gamma"]),
            "arnp_rec_only": replace(fbase, recurrent_plasticity=True, input_plasticity=False,
                                     plastic_lr=p_rc["plr"], recurrent_lr=p_rc["rlr"], input_lr=0.0,
                                     online_learning_rate=p_rc["plr"], owm_gamma=0.0),
            "arnp_in_only": replace(fbase, recurrent_plasticity=False, input_plasticity=True,
                                    plastic_lr=p_in["plr"], recurrent_lr=0.0, input_lr=p_in["ilr"],
                                    online_learning_rate=p_in["plr"], owm_gamma=0.0),
            "arnp_full_no_owm": replace(fbase, recurrent_plasticity=True, input_plasticity=True,
                                        plastic_lr=p_fn["plr"], recurrent_lr=p_fn["rlr"], input_lr=p_fn["ilr"],
                                        online_learning_rate=p_fn["plr"], owm_gamma=0.0),
            "arnp_full_owm": replace(fbase, recurrent_plasticity=True, input_plasticity=True,
                                     plastic_lr=p_fo["plr"], recurrent_lr=p_fo["rlr"], input_lr=p_fo["ilr"],
                                     online_learning_rate=p_fo["plr"], owm_gamma=p_fo["gamma"]),
            "gru60_sgd": replace(fbase, model="sgd", hidden_size=60,
                                 online_learning_rate=selected["gru60_sgd"]["olr"], owm_gamma=0.0, replay_buffer_size=0),
            "gru60_replay": replace(fbase, model="sgd", hidden_size=60,
                                    online_learning_rate=selected["gru60_replay"]["olr"], owm_gamma=0.0, replay_buffer_size=512),
        }
        for label, cfg in conds.items():
            _run_one(prefix, label, cfg, code_sha)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 study (Batteries 2.1 and 2.2)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--battery", choices=["2.1", "2.2", "all"], default="all")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        print(generate_all(RUNS_ROOT, REPORT))
        return
    REPORT.mkdir(parents=True, exist_ok=True)
    code_sha = code_hash()
    with worker_lock():
        if any(r.get("status") in {"starting", "running", "paused", "pausing", "stopping"} for r in list_runs()):
            raise RuntimeError("Ya existe un worker activo")
        if args.battery in {"2.1", "all"}:
            print("\n========== BATTERY 2.1 (bit0 -> bit1 -> bit0) ==========", flush=True)
            run_battery_2_1(args.device, code_sha)
        if args.battery in {"2.2", "all"}:
            print("\n========== BATTERY 2.2 (match_01 -> match_23 -> match_01) ==========", flush=True)
            run_battery_2_2(args.device, code_sha)
    print(generate_all(RUNS_ROOT, REPORT), flush=True)


if __name__ == "__main__":
    main()
