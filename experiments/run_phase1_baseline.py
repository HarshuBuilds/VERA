"""Run Phase 1 (v0.1.0) baseline training & evaluation across all 7 VERA tasks."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

import vera
from vera.data.tasks import TASK_REGISTRY, build_task_dataloaders, get_task_spec
from vera.evaluation.evaluator import Evaluator
from vera.models.baselines import MLPBaseline, StaticRecursiveModel, UnrolledResNet
from vera.training.checkpoint import load_checkpoint
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import load_config
from vera.utils.profiling import configure_cpu_threads, get_rss_mb
from vera.utils.seed import set_seed

ALL_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "sorting",
    "balanced_parens",
    "ood_length_gen",
    "grid_symbolic",
)

OOD_TASKS: set[str] = {"parity_cumulative", "ood_length_gen"}

MODEL_BUILDERS = {
    "StaticRecursiveModel": lambda spec, cfg: StaticRecursiveModel.from_task_spec(spec, cfg),
    "MLPBaseline": lambda spec, cfg: MLPBaseline.from_task_spec(spec, cfg),
    "UnrolledResNet": lambda spec, cfg: UnrolledResNet.from_task_spec(spec, cfg),
}


def _assert_no_nans(obj: Any, path: str = "root") -> None:
    """Recursively verify that a JSON-serializable object contains no NaN or Inf floats."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_nans(v, f"{path}[{idx}]")


def run_suite(
    config_path: str | Path = "configs/cpu_small.yaml",
    epochs: int = 10,
    seed: int = 42,
    tasks: tuple[str, ...] = ALL_TASKS,
    batch_size_override: int | None = 64,
    checkpoints_dir: str | Path = "checkpoints/v0.1.0",
    output_json: str | Path = "results/v0.1.0/baseline_summary.json",
) -> dict[str, Any]:
    """Train and evaluate all 3 Phase 1 baselines across the selected tasks."""
    cfg = load_config(config_path)
    if batch_size_override is not None:
        cfg.training.batch_size = int(batch_size_override)
    cfg.training.epochs = int(epochs)
    cfg.project.seed = int(seed)

    configure_cpu_threads(4, 1)
    torch.set_num_threads(4)

    ckpt_root = Path(checkpoints_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    suite_start = time.perf_counter()
    results_tasks: dict[str, Any] = {}
    evaluator = Evaluator(measure_latency=True, latency_runs=3)

    with tempfile.TemporaryDirectory(prefix="vera_p1_") as tmp_dir:
        for task_name in tasks:
            if task_name not in TASK_REGISTRY:
                raise ValueError(f"Unknown task: {task_name}")

            is_ood = task_name in OOD_TASKS
            task_start = time.perf_counter()
            spec = get_task_spec(task_name, profile=cfg.project.profile)
            loaders = build_task_dataloaders(
                task_name=task_name, config=cfg, seed=seed, ood=is_ood
            )

            task_models_out: dict[str, Any] = {}
            for model_name, builder in MODEL_BUILDERS.items():
                set_seed(seed)
                model = builder(spec, cfg)
                run_name = f"{task_name}_{model_name}"
                train_cfg = TrainConfig.from_vera_config(
                    cfg,
                    epochs=epochs,
                    seed=seed,
                    num_threads=4,
                    interop_threads=1,
                    checkpoints_dir=tmp_dir,
                    experiments_dir=tmp_dir,
                    run_name=run_name,
                    save_checkpoints=True,
                    save_json_logs=False,
                    measure_eval_latency=False,
                )

                trainer = Trainer(
                    model=model,
                    task_spec=spec,
                    config=cfg,
                    train_config=train_cfg,
                )
                t0 = time.perf_counter()
                train_metrics = trainer.fit(
                    train_loader=loaders["train"],
                    val_loader=loaders["val"],
                    epochs=epochs,
                )
                train_wall_sec = time.perf_counter() - t0

                best_src = Path(train_metrics.best_checkpoint_path or "")
                if not best_src.is_file():
                    raise RuntimeError(f"Missing best checkpoint for {run_name}")
                best_dst = ckpt_root / f"{task_name}_{model_name}_best.pt"
                shutil.copy2(best_src, best_dst)

                loaded = load_checkpoint(best_dst, restore_rng=False)
                best_model = loaded["model"]

                val_report = evaluator.evaluate(
                    best_model, loaders["val"], spec, split="val"
                )
                test_report = evaluator.evaluate(
                    best_model, loaders["test"], spec, split="test"
                )

                ood_report_dict: dict[str, Any] | None = None
                ood_t16_report_dict: dict[str, Any] | None = None
                if is_ood and "ood_test" in loaders:
                    ood_report = evaluator.evaluate(
                        best_model, loaders["ood_test"], spec, split="ood_test"
                    )
                    ood_report_dict = ood_report.to_dict()
                    if model_name == "StaticRecursiveModel":
                        ood_t16 = evaluator.evaluate(
                            best_model,
                            loaders["ood_test"],
                            spec,
                            split="ood_test_t16",
                            t_max_override=cfg.computation.ood_t_max,
                        )
                        ood_t16_report_dict = ood_t16.to_dict()

                best_idx = max(0, train_metrics.best_epoch - 1)
                train_acc_at_best = (
                    train_metrics.train_metric[best_idx]
                    if best_idx < len(train_metrics.train_metric)
                    else train_metrics.train_metric[-1]
                )
                train_loss_at_best = (
                    train_metrics.train_loss[best_idx]
                    if best_idx < len(train_metrics.train_loss)
                    else train_metrics.train_loss[-1]
                )

                peak_rss = max(
                    train_metrics.peak_rss_mb,
                    val_report.peak_rss_mb,
                    test_report.peak_rss_mb,
                    get_rss_mb(),
                )

                model_entry: dict[str, Any] = {
                    "checkpoint_path": str(best_dst.as_posix()),
                    "best_epoch": int(train_metrics.best_epoch),
                    "train_loss": float(train_loss_at_best),
                    "train_accuracy": float(train_acc_at_best),
                    "val_loss": float(val_report.loss),
                    "val_accuracy": float(val_report.primary_metric),
                    "val_exact_match": float(val_report.exact_match),
                    "test_loss": float(test_report.loss),
                    "test_accuracy": float(test_report.primary_metric),
                    "test_exact_match": float(test_report.exact_match),
                    "test_metrics": test_report.metrics,
                    "ood_accuracy": (
                        float(ood_report_dict["primary_metric"])
                        if ood_report_dict is not None
                        else None
                    ),
                    "ood_exact_match": (
                        float(ood_report_dict["exact_match"])
                        if ood_report_dict is not None
                        else None
                    ),
                    "ood_loss": (
                        float(ood_report_dict["loss"])
                        if ood_report_dict is not None
                        else None
                    ),
                    "ood_t16_accuracy": (
                        float(ood_t16_report_dict["primary_metric"])
                        if ood_t16_report_dict is not None
                        else None
                    ),
                    "ood_t16_exact_match": (
                        float(ood_t16_report_dict["exact_match"])
                        if ood_t16_report_dict is not None
                        else None
                    ),
                    "ood_retention_ratio": (
                        float(ood_report_dict["primary_metric"] / max(1e-9, test_report.primary_metric))
                        if ood_report_dict is not None
                        else None
                    ),
                    "active_params": int(test_report.active_params),
                    "total_params": int(test_report.total_params),
                    "est_flops": int(test_report.est_flops),
                    "mean_steps": float(test_report.mean_steps),
                    "latency_ms_per_sample": float(test_report.latency_ms_per_sample),
                    "rss_mb": float(peak_rss),
                    "train_wall_sec": float(train_wall_sec),
                    "history": {
                        "epochs": train_metrics.epochs,
                        "train_loss": train_metrics.train_loss,
                        "train_metric": train_metrics.train_metric,
                        "val_loss": train_metrics.val_loss,
                        "val_metric": train_metrics.val_metric,
                    },
                }
                task_models_out[model_name] = model_entry

                print(
                    f"[{task_name} | {model_name}] "
                    f"params={model_entry['active_params']} "
                    f"val={model_entry['val_accuracy']:.4f} "
                    f"test={model_entry['test_accuracy']:.4f} "
                    f"exact={model_entry['test_exact_match']:.4f} "
                    f"ood={model_entry['ood_accuracy'] if model_entry['ood_accuracy'] is not None else '-'} "
                    f"time={train_wall_sec:.1f}s",
                    flush=True,
                )

            results_tasks[task_name] = {
                "task_spec": spec.to_dict(),
                "task_wall_sec": float(time.perf_counter() - task_start),
                "models": task_models_out,
            }

    total_wall_sec = time.perf_counter() - suite_start
    summary: dict[str, Any] = {
        "metadata": {
            "vera_version": vera.__version__,
            "config_path": str(config_path),
            "profile": cfg.project.profile,
            "seed": seed,
            "epochs": epochs,
            "batch_size": cfg.training.batch_size,
            "lr": cfg.training.lr,
            "weight_decay": cfg.training.weight_decay,
            "t_steps": cfg.computation.t_max,
            "num_threads": 4,
            "command": " ".join(sys.argv),
            "total_wall_sec": float(total_wall_sec),
        },
        "tasks": results_tasks,
    }

    _assert_no_nans(summary)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 1 baseline summary to {out_path} in {total_wall_sec:.1f}s", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VERA v0.1.0 Phase 1 baseline suite.")
    parser.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tasks", nargs="+", default=list(ALL_TASKS))
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints/v0.1.0")
    parser.add_argument(
        "--output-json", type=str, default="results/v0.1.0/baseline_summary.json"
    )
    args = parser.parse_args()

    run_suite(
        config_path=args.config,
        epochs=args.epochs,
        seed=args.seed,
        tasks=tuple(args.tasks),
        batch_size_override=args.batch_size,
        checkpoints_dir=args.checkpoints_dir,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
