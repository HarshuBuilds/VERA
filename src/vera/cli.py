"""Unified command-line interface for VERA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import torch.nn as nn

from vera import __version__
from vera.data.base import TaskSpec
from vera.data.tasks import TASK_REGISTRY, build_task_dataloaders, get_task_spec
from vera.evaluation.evaluator import Evaluator
from vera.models.baselines import MLPBaseline, StaticRecursiveModel, UnrolledResNet
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import inspect_checkpoint, load_checkpoint
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import configure_cpu_threads
from vera.utils.seed import set_seed

MODEL_FACTORIES: dict[str, Callable[[TaskSpec, VERAConfig], nn.Module]] = {
    "vera": lambda spec, cfg: VERAModel.from_task_spec(spec, cfg),
    "static_recursive": lambda spec, cfg: StaticRecursiveModel.from_task_spec(spec, cfg),
    "mlp": lambda spec, cfg: MLPBaseline.from_task_spec(spec, cfg),
    "unrolled_resnet": lambda spec, cfg: UnrolledResNet.from_task_spec(spec, cfg),
}


def _build_model(model_name: str, task_spec: TaskSpec, config: VERAConfig) -> nn.Module:
    if model_name not in MODEL_FACTORIES:
        raise ValueError(
            f"Unknown model {model_name!r}; expected one of {sorted(MODEL_FACTORIES)}"
        )
    return MODEL_FACTORIES[model_name](task_spec, config)


def _handle_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seed = int(args.seed) if args.seed is not None else int(cfg.project.seed)
    set_seed(seed)
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)

    task_spec = get_task_spec(args.task, profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        task_name=args.task,
        config=cfg,
        seed=seed,
        ood=False,
    )
    model = _build_model(args.model, task_spec, cfg)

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

    train_cfg = TrainConfig.from_vera_config(cfg, **overrides)
    trainer = Trainer(model=model, task_spec=task_spec, config=cfg, train_config=train_cfg)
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
        )
        test_report_dict = test_report.to_dict()

    output_payload = {
        "task": args.task,
        "model": args.model,
        "seed": seed,
        "best_epoch": train_metrics.best_epoch,
        "best_val_loss": train_metrics.best_val_loss,
        "best_val_metric": train_metrics.best_val_metric,
        "best_checkpoint_path": train_metrics.best_checkpoint_path,
        "last_checkpoint_path": train_metrics.last_checkpoint_path,
        "metrics_json_path": train_metrics.metrics_json_path,
        "total_time_s": train_metrics.total_time_s,
        "peak_rss_mb": train_metrics.peak_rss_mb,
        "test_report": test_report_dict,
    }

    if args.json:
        print(json.dumps(output_payload, indent=2))
    else:
        print(
            f"[VERA train] task={args.task} model={args.model} seed={seed} "
            f"best_epoch={train_metrics.best_epoch} best_val_loss={train_metrics.best_val_loss:.4f} "
            f"best_val_metric={train_metrics.best_val_metric:.4f} time={train_metrics.total_time_s:.2f}s"
        )
        if test_report_dict is not None:
            print(
                f"[VERA test] {test_report_dict['primary_metric_name']}="
                f"{test_report_dict['primary_metric']:.4f} "
                f"exact_match={test_report_dict['exact_match']:.4f} "
                f"latency_ms={test_report_dict['latency_ms_per_sample']:.3f} "
                f"params={test_report_dict['active_params']}"
            )
    return 0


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
    )
    report_dict = report.to_dict()

    if args.json:
        print(json.dumps(report_dict, indent=2))
    else:
        print(
            f"[VERA eval] task={report.task_name} split={report.split} "
            f"loss={report.loss:.4f} {report.primary_metric_name}={report.primary_metric:.4f} "
            f"exact_match={report.exact_match:.4f} mean_steps={report.mean_steps:.2f} "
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
    train_p.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    train_p.add_argument("--task", type=str, required=True, choices=sorted(TASK_REGISTRY.keys()))
    train_p.add_argument(
        "--model",
        type=str,
        default="static_recursive",
        choices=sorted(MODEL_FACTORIES.keys()),
    )
    train_p.add_argument("--epochs", type=int, default=None)
    train_p.add_argument("--seed", type=int, default=None)
    train_p.add_argument("--lr", type=float, default=None)
    train_p.add_argument("--run-name", type=str, default=None)
    train_p.add_argument("--checkpoints-dir", type=str, default=None)
    train_p.add_argument("--experiments-dir", type=str, default=None)
    train_p.add_argument("--resume", type=str, default=None)
    train_p.add_argument("--no-eval-test", action="store_true")
    train_p.add_argument("--json", action="store_true")
    train_p.set_defaults(handler=_handle_train)

    # eval
    eval_p = subparsers.add_parser("eval", help="Evaluate a saved checkpoint.")
    eval_p.add_argument("--checkpoint", type=str, required=True)
    eval_p.add_argument("--config", type=str, default=None)
    eval_p.add_argument("--task", type=str, default=None)
    eval_p.add_argument(
        "--split", type=str, default="test", choices=["val", "test", "ood_test"]
    )
    eval_p.add_argument("--t-max", type=int, default=None)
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for `python -m vera.cli`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
