"""CLI local. Nunca ejecuta contenido generado ni incorpora datos externos."""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import time

from .config import ExperimentConfig
from .control import RUNS_ROOT, atomic_json, read_json, resource_status, run_path


def parser():
    top = argparse.ArgumentParser(description="Laboratorio ARNP")
    commands = top.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    train = commands.add_parser("train")
    train.add_argument("--model", choices=["plastic", "frozen", "gru", "sgd"], default="plastic")
    train.add_argument("--steps", type=int, default=80)
    train.add_argument("--hidden-size", type=int, default=64)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--delay", type=int, default=0)
    train.add_argument("--run-id")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--config", type=Path, help="Configuración JSON exportada, sin ejecutar código")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--rule", choices=["bit0", "bit1", "xor", "and"], default="bit1")
    evaluation.add_argument("--context", default="transfer")
    evaluation.add_argument("--seed", type=int, default=1007)
    evaluation.add_argument("--count", type=int, default=128)
    evaluation.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    suite = commands.add_parser("suite")
    suite.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 31])
    suite.add_argument("--steps", type=int, default=80)
    suite.add_argument("--hidden-size", type=int, default=64)
    suite.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    suite.add_argument("--no-ablations", action="store_true")
    scale = commands.add_parser("scalability")
    scale.add_argument("--sizes", nargs="+", type=int, default=[64, 96, 128])
    scale.add_argument("--steps", type=int, default=5)
    scale.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    report = commands.add_parser("report")
    report.add_argument("--root", default="runs")
    report.add_argument("--output", default="reports")
    worker = commands.add_parser("worker")
    worker.add_argument("--run-id", required=True)
    worker.add_argument("--resume", action="store_true")
    return top


def matched_gru_size(target):
    # Count includes input/recurrent biases and binary readout.
    return min(range(16, 257), key=lambda h: abs((3 * h * (12 + h + 2) + 2 * h + 2) - target))


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "doctor":
        import torch
        info = resource_status()
        info.update(torch=torch.__version__, torch_cuda_build=torch.version.cuda)
        if info["cuda_available"]:
            x = torch.randn(32, 32, device="cuda")
            info["cuda_matmul_passed"] = bool(torch.isfinite(x @ x).all())
        print(json.dumps(info, indent=2))
        return
    if args.command == "report":
        from .reporting import generate_report
        print(generate_report(args.root, args.output))
        return
    if args.command == "evaluate":
        from .runner import evaluate, load_model, select_device
        from .tasks import TaskSpec
        if not 8 <= args.count <= 1024:
            raise ValueError("count debe estar entre 8 y 1024")
        device = select_device(args.device)
        model, payload = load_model(args.checkpoint, device)
        result = evaluate(model, TaskSpec(rule=args.rule, context=args.context, seed=args.seed,
                          task_cue=payload["config"].get("protocol_version", 1) == 2),
                          args.count, device, payload["config"]["delay"], split="test")
        print(json.dumps({k: v for k, v in result.items() if k != "activity"}, indent=2))
        return
    from .runner import run_experiment
    if args.command == "worker":
        folder = run_path(args.run_id)
        try:
            run_experiment(ExperimentConfig(**read_json(folder / "config.json")), folder, args.resume)
        except Exception as exc:
            atomic_json(folder / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            raise
    elif args.command == "train":
        cfg = ExperimentConfig(model=args.model, hidden_size=args.hidden_size, seed=args.seed,
                               train_steps=args.steps, device=args.device, delay=args.delay)
        if args.config:
            cfg = ExperimentConfig(**json.loads(args.config.read_text(encoding="utf-8"))).validate()
        run_id = args.run_id or f"manual-{args.model}-h{args.hidden_size}-s{args.seed}-{time.time_ns()}"
        folder = run_path(run_id)
        if args.resume:
            cfg = ExperimentConfig(**read_json(folder / "config.json"))
        elif folder.exists():
            raise ValueError("La corrida existe; elegí otro nombre o --resume")
        atomic_json(folder / "command.json", {"action": "run"})
        print(json.dumps(run_experiment(cfg, folder, args.resume), indent=2))
    elif args.command == "suite":
        h = args.hidden_size
        gh = matched_gru_size(h * h + 15 * h + 2)
        for seed in args.seeds:
            base = ExperimentConfig(train_steps=args.steps, hidden_size=h, seed=seed, device=args.device)
            conditions = [("plastic", base), ("frozen", replace(base, model="frozen")),
                          ("gru", replace(base, model="gru", hidden_size=gh)),
                          ("sgd", replace(base, model="sgd", hidden_size=gh))]
            if not args.no_ablations:
                conditions += [(f"no_{flag}", replace(base, **{flag: False}))
                               for flag in ["recurrence", "inhibition", "modulation", "consolidation"]]
            for label, cfg in conditions:
                folder = RUNS_ROOT / f"suite-{label}-h{cfg.hidden_size}-s{seed}-n{args.steps}"
                if (folder / "summary.json").exists():
                    print(f"Completada previamente: {folder.name}", flush=True)
                    continue
                print(f"Iniciando {folder.name}", flush=True)
                atomic_json(folder / "command.json", {"action": "run"})
                summary = run_experiment(cfg, folder, resume=(folder / "checkpoint.pt").exists())
                print(f"{folder.name}: retención={summary['retention']:.3f}, transferencia={summary['transfer']:.3f}", flush=True)
    elif args.command == "scalability":
        rows = []
        import psutil
        import torch
        from .runner import present, select_device, seed_everything
        from .models import ModelConfig, build_model
        for h in args.sizes:
            ExperimentConfig(hidden_size=h, train_steps=args.steps).validate()
            extra_ram_budget = max(128 * 1024**2, 32 * h * h * 4)
            if psutil.virtual_memory().available < extra_ram_budget:
                rows.append({"hidden_size": h, "skipped": "RAM disponible inferior al margen conservador de 128 MiB"})
                break
            device = select_device(args.device)
            seed_everything(7)
            model = build_model(ModelConfig(hidden_size=h), device)
            opt = torch.optim.Adam(model.parameters(), lr=0.003)
            x = torch.randn(32, 12, device=device)
            y = torch.randint(0, 2, (32,), device=device)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args.steps):
                opt.zero_grad(set_to_none=True)
                logits, _, _, _, _ = present(model, x)
                loss = torch.nn.functional.cross_entropy(logits, y)
                loss.backward()
                opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            rows.append({"hidden_size": h, "steps": args.steps, "batch_size": 32, "device": device,
                         "seconds": time.perf_counter() - start,
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0,
                         "process_ram_mb": psutil.Process().memory_info().rss / 1024**2,
                         "source": "real_synthetic", "note": "Includes first-call overhead; not a throughput ranking."})
            del model, opt, x, y
            if device == "cuda":
                torch.cuda.empty_cache()
        atomic_json(Path("reports") / "scalability.json", rows)
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
