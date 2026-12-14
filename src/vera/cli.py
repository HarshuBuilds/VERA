"""Unified command-line interface for VERA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import torch.nn as nn

from vera import __version__
from vera.computation.halting import HaltingMode
from vera.data.base import TaskSpec
from vera.data.tasks import TASK_REGISTRY, build_task_dataloaders, get_task_spec
from vera.evaluation.benchmarks import (
    AblationRunner,
    BenchmarkRunner,
    DEFAULT_ABLATIONS,
    DEFAULT_BENCHMARK_MODELS,
)
from vera.evaluation.evaluator import Evaluator
from vera.evolution.controller import SelfEvolutionController
from vera.evolution.metrics import ContributionTracker
from vera.models.baselines import (
    MLPBaseline,
    SmallGRUBaseline,
    SmallTransformerBaseline,
    StaticRecursiveModel,
    UnrolledResNet,
)
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import inspect_checkpoint, load_checkpoint
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import configure_cpu_threads, count_active_params
from vera.utils.seed import set_seed
from vera.visualization.plots import generate_all_plots

HALTING_MODE_CHOICES: tuple[str, ...] = tuple(m.value for m in HaltingMode)

MODEL_FACTORIES: dict[str, Callable[..., nn.Module]] = {
    "vera": lambda spec, cfg, halting_mode=None, t_steps=None: VERAModel.from_task_spec(
        spec, cfg, t_steps=t_steps, halting_mode=halting_mode
    ),
    "static_recursive": lambda spec, cfg, halting_mode=None, t_steps=None: StaticRecursiveModel.from_task_spec(
        spec, cfg, t_steps=t_steps
    ),
    "mlp": lambda spec, cfg, halting_mode=None, t_steps=None: MLPBaseline.from_task_spec(spec, cfg),
    "unrolled_resnet": lambda spec, cfg, halting_mode=None, t_steps=None: UnrolledResNet.from_task_spec(
        spec, cfg
    ),
    "small_gru": lambda spec, cfg, halting_mode=None, t_steps=None: SmallGRUBaseline.from_task_spec(
        spec, cfg
    ),
    "small_transformer": lambda spec, cfg, halting_mode=None, t_steps=None: SmallTransformerBaseline.from_task_spec(
        spec, cfg
    ),
}


def _build_model(
    model_name: str,
    task_spec: TaskSpec,
    config: VERAConfig,
    *,
    halting_mode: str | None = None,
    t_steps: int | None = None,
) -> nn.Module:
    if model_name not in MODEL_FACTORIES:
        raise ValueError(
            f"Unknown model {model_name!r}; expected one of {sorted(MODEL_FACTORIES)}"
        )
    if halting_mode is not None and model_name != "vera":
        raise ValueError("`--halting-mode` is only supported when `--model vera`.")
    return MODEL_FACTORIES[model_name](
        task_spec, config, halting_mode=halting_mode, t_steps=t_steps
    )


def _build_evolution_components(
    cfg: VERAConfig,
    model: nn.Module,
    enable_evolve: bool,
) -> tuple[SelfEvolutionController | None, ContributionTracker | None]:
    if not enable_evolve:
        return None, None
    if not hasattr(model, "graph"):
        raise ValueError(
            "Self-evolution requires `--model vera` (VERAModel with a ComputationalGraph)."
        )
    cfg.evolution.enabled = True
    tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
    controller = SelfEvolutionController(cfg)
    return controller, tracker


def _run_train_or_evolve(args: argparse.Namespace, *, force_evolve: bool = False) -> int:
    cfg = load_config(args.config)
    seed = int(args.seed) if args.seed is not None else int(cfg.project.seed)
    set_seed(seed)
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)

    if getattr(args, "warmup_epochs", None) is not None:
        cfg.evolution.warmup_epochs = int(args.warmup_epochs)
    if getattr(args, "interval_epochs", None) is not None:
        cfg.evolution.interval_epochs = int(args.interval_epochs)
    if getattr(args, "trial_steps", None) is not None:
        cfg.evolution.trial_steps = int(args.trial_steps)

    if getattr(args, "t_max", None) is not None:
        cfg.computation.t_max = int(args.t_max)
        if cfg.computation.t_max < cfg.computation.t_min:
            cfg.computation.t_min = cfg.computation.t_max
    if getattr(args, "halting_mode", None) is not None:
        cfg.computation.halting_mode = str(args.halting_mode)

    model_name = "vera" if force_evolve else str(args.model)
    enable_evolve = force_evolve or bool(getattr(args, "evolve", False))
    halting_mode_arg = getattr(args, "halting_mode", None)
    t_max_arg = getattr(args, "t_max", None)

    task_spec = get_task_spec(args.task, profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        task_name=args.task,
        config=cfg,
        seed=seed,
        ood=False,
    )
    model = _build_model(
        model_name,
        task_spec,
        cfg,
        halting_mode=halting_mode_arg,
        t_steps=t_max_arg,
    )
    evolution_controller, contribution_tracker = _build_evolution_components(
        cfg, model, enable_evolve
    )

    overrides: dict[str, Any] = {"seed": seed}
    if args.epochs is not None:
        overrides["epochs"] = int(args.epochs)
    if args.lr is not None:
        overrides["lr"] = float(args.lr)
    if args.run_name is not None:
        overrides["run_name"] = str(args.run_name)
    if args.checkpoints_dir is not None:
        overrides["checkpoints_dir"] = str(args.checkpoints_dir)
    if args.experiments_dir is not None:
        overrides["experiments_dir"] = str(args.experiments_dir)
    if halting_mode_arg is not None:
        overrides["eval_halting_mode"] = str(halting_mode_arg)

    train_cfg = TrainConfig.from_vera_config(cfg, **overrides)
    trainer = Trainer(
        model=model,
        task_spec=task_spec,
        config=cfg,
        train_config=train_cfg,
        evolution_controller=evolution_controller,
        contribution_tracker=contribution_tracker,
    )
    train_metrics = trainer.fit(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=train_cfg.epochs,
        resume_from=args.resume,
    )

    test_report_dict: dict[str, Any] | None = None
    if not args.no_eval_test:
        evaluator = Evaluator(measure_latency=True)
        test_report = evaluator.evaluate(
            model=model,
            dataloader=loaders["test"],
            task_spec=task_spec,
            split="test",
            device=train_cfg.device,
            t_max_override=t_max_arg,
            halting_mode=halting_mode_arg,
        )
        test_report_dict = test_report.to_dict()

    graph_obj = getattr(model, "graph", None)
    node_count = len(graph_obj.nodes) if graph_obj is not None and hasattr(graph_obj, "nodes") else None
    edge_count = (
        len(graph_obj.edge_weights)
        if graph_obj is not None and hasattr(graph_obj, "edge_weights")
        else None
    )
    evo_events = list(train_metrics.evolution_history or [])
    accepted_mutations = sum(1 for ev in evo_events if ev.get("accepted"))
    rejected_mutations = len(evo_events) - accepted_mutations
    active_params = count_active_params(model)

    output_payload: dict[str, Any] = {
        "task": args.task,
        "model": model_name,
        "seed": seed,
        "evolve_enabled": enable_evolve,
        "halting_mode": halting_mode_arg or (model.halting_mode.value if hasattr(model, "halting_mode") else "fixed"),
        "mean_steps": (
            test_report_dict["mean_steps"]
            if test_report_dict is not None
            else (train_metrics.mean_steps[-1] if train_metrics.mean_steps else None)
        ),
        "compute_savings_vs_tmax": (
            test_report_dict["compute_savings_vs_tmax"]
            if test_report_dict is not None
            else None
        ),
        "best_epoch": train_metrics.best_epoch,
        "best_val_loss": train_metrics.best_val_loss,
        "best_val_metric": train_metrics.best_val_metric,
        "best_checkpoint_path": train_metrics.best_checkpoint_path,
        "last_checkpoint_path": train_metrics.last_checkpoint_path,
        "metrics_json_path": train_metrics.metrics_json_path,
        "evolution_log_path": train_metrics.evolution_log_path,
        "active_params": active_params,
        "node_count": node_count,
        "edge_count": edge_count,
        "evolution_cycles": len(evo_events),
        "accepted_mutations": accepted_mutations,
        "rejected_mutations": rejected_mutations,
        "total_time_s": train_metrics.total_time_s,
        "peak_rss_mb": train_metrics.peak_rss_mb,
        "test_report": test_report_dict,
    }

    if args.json:
        print(json.dumps(output_payload, indent=2))
    else:
        print(
            f"[VERA train] task={args.task} model={model_name} seed={seed} "
            f"best_epoch={train_metrics.best_epoch} best_val_loss={train_metrics.best_val_loss:.4f} "
            f"best_val_metric={train_metrics.best_val_metric:.4f} time={train_metrics.total_time_s:.2f}s"
        )
        if enable_evolve:
            print(
                f"[VERA evolve] task={args.task} nodes={node_count} edges={edge_count} "
                f"params={active_params} cycles={len(evo_events)} "
                f"accepted={accepted_mutations} rejected={rejected_mutations} "
                f"log={train_metrics.evolution_log_path}"
            )
        if test_report_dict is not None:
            print(
                f"[VERA test] {test_report_dict['primary_metric_name']}="
                f"{test_report_dict['primary_metric']:.4f} "
                f"exact_match={test_report_dict['exact_match']:.4f} "
                f"mean_steps={test_report_dict['mean_steps']:.2f} "
                f"compute_savings={test_report_dict['compute_savings_vs_tmax']:.2%} "
                f"latency_ms={test_report_dict['latency_ms_per_sample']:.3f} "
                f"params={test_report_dict['active_params']}"
            )
    return 0


def _handle_train(args: argparse.Namespace) -> int:
    return _run_train_or_evolve(args, force_evolve=False)


def _handle_evolve(args: argparse.Namespace) -> int:
    return _run_train_or_evolve(args, force_evolve=True)


def _handle_eval(args: argparse.Namespace) -> int:
    loaded = load_checkpoint(args.checkpoint, restore_rng=False)
    cfg: VERAConfig = load_config(args.config) if args.config else loaded["config"]
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)

    task_name = args.task or loaded["task_spec"].name
    task_spec = get_task_spec(task_name, profile=cfg.project.profile)
    seed = int(args.seed) if args.seed is not None else int(cfg.project.seed)

    need_ood = args.split == "ood_test"
    loaders = build_task_dataloaders(
        task_name=task_name,
        config=cfg,
        seed=seed,
        ood=need_ood,
    )
    if args.split not in loaders:
        raise ValueError(f"Split {args.split!r} not available; got {sorted(loaders)}")

    evaluator = Evaluator(measure_latency=True)
    report = evaluator.evaluate(
        model=loaded["model"],
        dataloader=loaders[args.split],
        task_spec=task_spec,
        split=args.split,
        device=cfg.runtime.device,
        t_max_override=args.t_max,
        halting_mode=getattr(args, "halting_mode", None),
    )
    report_dict = report.to_dict()

    if args.json:
        print(json.dumps(report_dict, indent=2))
    else:
        print(
            f"[VERA eval] task={report.task_name} split={report.split} "
            f"loss={report.loss:.4f} {report.primary_metric_name}={report.primary_metric:.4f} "
            f"exact_match={report.exact_match:.4f} mean_steps={report.mean_steps:.2f} "
            f"compute_savings={report.compute_savings_vs_tmax:.2%} "
            f"latency_ms={report.latency_ms_per_sample:.3f} params={report.active_params}"
        )
    return 0


def _handle_inspect_ckpt(args: argparse.Namespace) -> int:
    ckpt_path = args.checkpoint or args.checkpoint_pos
    if not ckpt_path:
        raise ValueError("Provide a checkpoint path via `--checkpoint` or positional argument.")
    summary = inspect_checkpoint(Path(ckpt_path))
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        topo_info = ""
        if summary.get("has_topology"):
            topo_info = (
                f" nodes={summary.get('topology_nodes')} "
                f"edges={summary.get('topology_edges')}"
            )
        print(
            f"[VERA ckpt] schema={summary['schema_version']} vera={summary['vera_version']} "
            f"model={summary['model_type']} task={summary['task_name']} "
            f"epoch={summary['epoch']} params={summary['active_params']} "
            f"best_val_loss={summary['best_val_loss']:.4f} "
            f"best_val_metric={summary['best_val_metric']:.4f} "
            f"has_topology={summary['has_topology']}{topo_info}"
        )
    return 0


def _handle_benchmark(args: argparse.Namespace) -> int:
    runner = BenchmarkRunner(config=args.config)
    summary = runner.run(
        tasks=args.tasks,
        models=args.models,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        checkpoints_dir=args.checkpoints_dir,
        save_checkpoints=args.save_checkpoints,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        meta = summary["metadata"]
        print(
            f"[VERA benchmark] profile={meta['profile']} tasks={len(meta['tasks'])} "
            f"models={len(meta['models'])} seeds={meta['seeds']} "
            f"wall={meta['total_wall_sec']:.2f}s artifacts={summary['artifacts']}"
        )
        for row in summary["aggregated"]:
            print(
                f"  - {row['task']} | {row['variant']}: "
                f"metric={row['primary_metric_mean']:.4f}±{row['primary_metric_std']:.4f} "
                f"params={row['active_params_mean']:.0f} "
                f"steps={row['mean_steps_mean']:.2f}"
            )
    return 0


def _handle_ablate(args: argparse.Namespace) -> int:
    runner = AblationRunner(config=args.config)
    summary = runner.run(
        tasks=args.tasks,
        ablations=args.ablations,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        checkpoints_dir=args.checkpoints_dir,
        save_checkpoints=args.save_checkpoints,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        meta = summary["metadata"]
        print(
            f"[VERA ablate] profile={meta['profile']} tasks={len(meta['tasks'])} "
            f"ablations={len(meta['ablations'])} seeds={meta['seeds']} "
            f"wall={meta['total_wall_sec']:.2f}s artifacts={summary['artifacts']}"
        )
        for row in summary["aggregated"]:
            print(
                f"  - {row['task']} | {row['variant']}: "
                f"metric={row['primary_metric_mean']:.4f}±{row['primary_metric_std']:.4f} "
                f"delta={row.get('delta_metric_vs_full', 0.0):+.4f} "
                f"steps={row['mean_steps_mean']:.2f}"
            )
    return 0


def _handle_visualize(args: argparse.Namespace) -> int:
    generated = generate_all_plots(
        summary_json_paths=args.inputs,
        out_dir=args.output_dir,
        dpi=int(args.dpi),
    )
    payload = {"output_dir": str(args.output_dir), "figures": [str(p) for p in generated]}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"[VERA visualize] generated {len(generated)} figure(s) in {args.output_dir}")
        for fig_path in generated:
            print(f"  - {fig_path}")
    return 0


def _add_suite_runner_args(subparser: argparse.ArgumentParser) -> None:
    """Register shared multi-seed benchmark and ablation CLI arguments."""
    subparser.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    subparser.add_argument(
        "--tasks",
        nargs="+",
        default=sorted(TASK_REGISTRY.keys()),
        choices=sorted(TASK_REGISTRY.keys()),
    )
    subparser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    subparser.add_argument("--epochs", type=int, default=None)
    subparser.add_argument("--batch-size", type=int, default=None)
    subparser.add_argument("--output-dir", type=str, default="results/tables")
    subparser.add_argument("--checkpoints-dir", type=str, default=None)
    subparser.add_argument("--save-checkpoints", action="store_true")
    subparser.add_argument("--json", action="store_true")


def _add_common_train_args(subparser: argparse.ArgumentParser) -> None:
    """Register shared training, checkpointing, and evolution CLI arguments."""
    subparser.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    subparser.add_argument(
        "--task", type=str, required=True, choices=sorted(TASK_REGISTRY.keys())
    )
    subparser.add_argument("--epochs", type=int, default=None)
    subparser.add_argument("--seed", type=int, default=None)
    subparser.add_argument("--lr", type=float, default=None)
    subparser.add_argument(
        "--halting-mode",
        type=str,
        default=None,
        choices=list(HALTING_MODE_CHOICES),
        help="Adaptive halting policy (for VERAModel).",
    )
    subparser.add_argument(
        "--t-max",
        type=int,
        default=None,
        help="Override maximum recursion depth T_max.",
    )
    subparser.add_argument("--warmup-epochs", type=int, default=None)
    subparser.add_argument("--interval-epochs", type=int, default=None)
    subparser.add_argument("--trial-steps", type=int, default=None)
    subparser.add_argument("--run-name", type=str, default=None)
    subparser.add_argument("--checkpoints-dir", type=str, default=None)
    subparser.add_argument("--experiments-dir", type=str, default=None)
    subparser.add_argument("--resume", type=str, default=None)
    subparser.add_argument("--no-eval-test", action="store_true")
    subparser.add_argument("--json", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser with extensible subcommand hooks."""
    parser = argparse.ArgumentParser(
        prog="vera",
        description="VERA: Variable-structure Evolving Recursive Architecture CLI",
    )
    parser.add_argument("--version", action="version", version=f"vera {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    train_p = subparsers.add_parser("train", help="Train a VERA or baseline model on a task.")
    _add_common_train_args(train_p)
    train_p.add_argument(
        "--model",
        type=str,
        default="static_recursive",
        choices=sorted(MODEL_FACTORIES.keys()),
    )
    train_p.add_argument(
        "--evolve",
        action="store_true",
        help="Enable self-evolution (requires --model vera).",
    )
    train_p.set_defaults(handler=_handle_train)

    # evolve
    evolve_p = subparsers.add_parser(
        "evolve",
        help="Train VERAModel with ContributionTracker and SelfEvolutionController.",
    )
    _add_common_train_args(evolve_p)
    evolve_p.set_defaults(handler=_handle_evolve)

    # eval
    eval_p = subparsers.add_parser("eval", help="Evaluate a saved checkpoint.")
    eval_p.add_argument("--checkpoint", type=str, required=True)
    eval_p.add_argument("--config", type=str, default=None)
    eval_p.add_argument("--task", type=str, default=None)
    eval_p.add_argument(
        "--split", type=str, default="test", choices=["val", "test", "ood_test"]
    )
    eval_p.add_argument("--t-max", type=int, default=None)
    eval_p.add_argument(
        "--halting-mode",
        type=str,
        default=None,
        choices=list(HALTING_MODE_CHOICES),
        help="Override halting policy at evaluation time.",
    )
    eval_p.add_argument("--seed", type=int, default=None)
    eval_p.add_argument("--json", action="store_true")
    eval_p.set_defaults(handler=_handle_eval)

    # inspect-ckpt
    ckpt_p = subparsers.add_parser(
        "inspect-ckpt", help="Inspect metadata, schema version, and topology of a checkpoint."
    )
    ckpt_p.add_argument("checkpoint_pos", nargs="?", default=None)
    ckpt_p.add_argument("--checkpoint", type=str, default=None)
    ckpt_p.add_argument("--json", action="store_true")
    ckpt_p.set_defaults(handler=_handle_inspect_ckpt)

    # benchmark
    bench_p = subparsers.add_parser(
        "benchmark", help="Run multi-seed model benchmark suite and export CSV/JSON tables."
    )
    _add_suite_runner_args(bench_p)
    bench_p.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_BENCHMARK_MODELS),
        choices=list(DEFAULT_BENCHMARK_MODELS),
    )
    bench_p.set_defaults(handler=_handle_benchmark)

    # ablate
    ablate_p = subparsers.add_parser(
        "ablate", help="Run multi-seed ablation suite against vera_full."
    )
    _add_suite_runner_args(ablate_p)
    ablate_p.add_argument(
        "--ablations",
        nargs="+",
        default=list(DEFAULT_ABLATIONS),
        choices=list(DEFAULT_ABLATIONS),
    )
    ablate_p.set_defaults(handler=_handle_ablate)

    # visualize
    vis_p = subparsers.add_parser(
        "visualize", help="Generate publication-ready Matplotlib figures from summary JSONs."
    )
    vis_p.add_argument("--inputs", nargs="+", required=True, help="Summary JSON file paths.")
    vis_p.add_argument("--output-dir", type=str, default="results/figures")
    vis_p.add_argument("--dpi", type=int, default=300)
    vis_p.add_argument("--json", action="store_true")
    vis_p.set_defaults(handler=_handle_visualize)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for `python -m vera.cli`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
