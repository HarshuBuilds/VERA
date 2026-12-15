"""Run VERA V2.0.1 CPU-small baseline across Benchmarks A-F (5-split + OOD up to L=128)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

import vera
from vera.data.base import collate_task_batch
from vera.data.tasks import build_task_dataset, get_task_spec
from vera.evaluation.benchmarks import (
    _apply_overrides,
    _build_model_by_name,
    _compute_config_sha256,
    _execute_single_run,
    _get_git_sha,
)
from vera.evaluation.evaluator import Evaluator
from vera.evolution.controller import SelfEvolutionController
from vera.evolution.metrics import ContributionTracker
from vera.models.baselines import StaticRecursiveModel
from vera.models.vera_model import VERAModel
from vera.utils.config import load_config
from vera.utils.profiling import configure_cpu_threads, count_total_params, get_rss_mb
from vera.utils.seed import set_seed

V2_BENCHMARK_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "grid_symbolic",
)

V2_BASELINE_MODELS: tuple[str, ...] = (
    "vera_full",
    "static_recursive",
    "small_gru",
)

# Task-specific targeted evaluation lengths / operator-count token lengths
TARGET_LENGTH_EVALS: dict[str, tuple[tuple[str, str, int], ...]] = {
    "parity_cumulative": (("ood_L64", "ood_test", 64), ("ood_L128", "ood_test", 128)),
    "balanced_parens": (("ood_L64", "ood_test", 64), ("ood_L128", "ood_test", 128)),
    "sorting": (("ood_L32", "ood_test", 32), ("ood_L64", "ood_test", 64)),
    "sequence_copy_reverse": (("ood_L64", "ood_test", 64), ("ood_L128", "ood_test", 128)),
    # token length = 2 * num_ops + 1 => 3-op is 7 tokens, 5-op is 11 tokens
    "modular_arithmetic": (("id_3op", "final_test", 7), ("id_5op", "final_test", 11)),
    "grid_symbolic": (),
}

V2_MANDATORY_TARGETS: dict[str, dict[str, float]] = {
    "parity_cumulative": {"ood_L64_exact_match": 0.95, "ood_L128_exact_match": 0.90},
    "balanced_parens": {"ood_L64_exact_match": 0.90, "ood_L128_exact_match": 0.80},
    "sorting": {"ood_L32_exact_match": 0.85, "ood_L64_exact_match": 0.75},
    "sequence_copy_reverse": {"ood_L64_exact_match": 0.95, "ood_L128_exact_match": 0.90},
    "modular_arithmetic": {"id_3op_exact_match": 0.90, "id_5op_exact_match": 0.80},
    "grid_symbolic": {"ood_or_id_exact_grid_match": 0.25},
}


def _assert_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float at {path}: {obj}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_targeted_splits(
    model: Any,
    task_name: str,
    cfg: Any,
    seed: int,
    evaluator: Evaluator,
    eval_samples: int,
    eval_halting_mode: str | None,
) -> dict[str, dict[str, float]]:
    """Evaluate trained model at Benchmark A-F targeted lengths / op counts."""
    targets = TARGET_LENGTH_EVALS.get(task_name, ())
    if not targets:
        return {}

    spec = get_task_spec(task_name, profile=cfg.project.profile)
    is_recursive = isinstance(model, (VERAModel, StaticRecursiveModel))
    results: dict[str, dict[str, float]] = {}

    for label, split_name, tok_len in targets:
        ds = build_task_dataset(
            task_name=task_name,
            split=split_name,
            num_samples=eval_samples,
            seed=seed,
            profile=cfg.project.profile,
            v2_mode=True,
            length_override=tok_len,
        )
        loader = DataLoader(
            ds,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_task_batch,
        )
        t_override = (
            cfg.computation.ood_t_max
            if (is_recursive and split_name == "ood_test")
            else None
        )
        rep = evaluator.evaluate(
            model=model,
            dataloader=loader,
            task_spec=spec,
            split=label,
            t_max_override=t_override,
            halting_mode=eval_halting_mode,
        )
        results[label] = {
            "primary_metric": float(rep.primary_metric),
            "exact_match": float(rep.exact_match),
            "mean_steps": float(rep.mean_steps),
            "loss": float(rep.loss),
            "dataset_sha256": ds.manifest.dataset_sha256 if ds.manifest else "",
        }
    return results


def run_v2_0_1_baseline(
    config_path: str | Path = "configs/v2_cpu_small.yaml",
    output_dir: str | Path = "results/v2/v2.0.1",
    seed: int = 42,
    epochs: int = 8,
    batch_size: int = 64,
    train_samples: int = 800,
    evo_val_samples: int = 200,
    hparam_val_samples: int = 200,
    final_test_samples: int = 200,
    ood_test_samples: int = 200,
    targeted_eval_samples: int = 128,
) -> dict[str, Any]:
    """Train and evaluate V2.0.1 baseline models across Benchmarks A-F on CPU."""
    t_suite_start = time.perf_counter()
    base_cfg = load_config(config_path)
    configure_cpu_threads(base_cfg.runtime.num_threads, base_cfg.runtime.interop_threads)
    evaluator = Evaluator(measure_latency=True, latency_runs=2)

    sample_overrides = {
        "train": train_samples,
        "evo_val": evo_val_samples,
        "hparam_val": hparam_val_samples,
        "final_test": final_test_samples,
        "ood_test": ood_test_samples,
    }

    runs: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []

    for task_name in V2_BENCHMARK_TASKS:
        for model_name in V2_BASELINE_MODELS:
            run_cfg = _apply_overrides(
                base_cfg,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                sample_overrides=sample_overrides,
            )
            set_seed(seed)
            spec = get_task_spec(task_name, profile=run_cfg.project.profile)
            model, supports_evo = _build_model_by_name(model_name, spec, run_cfg)

            controller = None
            tracker = None
            eval_mode = None
            if supports_evo:
                eval_mode = run_cfg.computation.halting_mode
                if run_cfg.evolution.enabled:
                    tracker = ContributionTracker(
                        utility_weights=run_cfg.evolution.utility_weights
                    )
                    controller = SelfEvolutionController(config=run_cfg)

            rec = _execute_single_run(
                task_name=task_name,
                variant_name=model_name,
                model=model,
                cfg=run_cfg,
                seed=seed,
                evaluator=evaluator,
                controller=controller,
                tracker=tracker,
                eval_halting_mode=eval_mode,
                save_checkpoints=False,
            )
            total_params = count_total_params(model)
            targeted = _evaluate_targeted_splits(
                model=model,
                task_name=task_name,
                cfg=run_cfg,
                seed=seed,
                evaluator=evaluator,
                eval_samples=targeted_eval_samples,
                eval_halting_mode=eval_mode,
            )

            rec["total_params"] = int(total_params)
            rec["targeted_evals"] = targeted
            rec["v2_targets"] = V2_MANDATORY_TARGETS.get(task_name, {})
            runs.append(rec)

            flat = {
                "task": task_name,
                "variant": model_name,
                "seed": seed,
                "vera_version": rec["vera_version"],
                "active_params": rec["active_params"],
                "total_params": total_params,
                "init_nodes": rec["init_nodes"],
                "final_nodes": rec["final_nodes"],
                "init_edges": rec["init_edges"],
                "final_edges": rec["final_edges"],
                "accepted_mutations": rec["accepted_mutations"],
                "best_epoch": rec["best_epoch"],
                "val_accuracy": rec["val_accuracy"],
                "test_accuracy": rec["test_accuracy"],
                "test_exact_match": rec["test_exact_match"],
                "ood_accuracy": rec["ood_accuracy"],
                "ood_exact_match": rec["ood_exact_match"],
                "ood_L32_exact_match": targeted.get("ood_L32", {}).get("exact_match"),
                "ood_L64_exact_match": targeted.get("ood_L64", {}).get("exact_match"),
                "ood_L128_exact_match": targeted.get("ood_L128", {}).get("exact_match"),
                "id_3op_exact_match": targeted.get("id_3op", {}).get("exact_match"),
                "id_5op_exact_match": targeted.get("id_5op", {}).get("exact_match"),
                "mean_steps": rec["mean_steps"],
                "compute_savings_vs_tmax": rec["compute_savings_vs_tmax"],
                "latency_ms_per_sample": rec["latency_ms_per_sample"],
                "rss_mb": rec["rss_mb"],
                "train_wall_sec": rec["train_wall_sec"],
                "dataset_sha256": rec["dataset_sha256"],
            }
            flat_rows.append(flat)
            print(
                f"[V2.0.1] {task_name:22s} | {model_name:16s} | "
                f"test_acc={rec['test_accuracy']:.4f} | test_em={rec['test_exact_match']:.4f} | "
                f"ood_em={rec['ood_exact_match']:.4f} | steps={rec['mean_steps']:.2f} | "
                f"params={rec['active_params']} | nodes={rec['init_nodes']}->{rec['final_nodes']} | "
                f"wall={rec['train_wall_sec']:.1f}s",
                flush=True,
            )

    summary = {
        "metadata": {
            "milestone": "V2.0.1",
            "vera_version": vera.__version__,
            "git_sha": _get_git_sha(),
            "profile": base_cfg.project.profile,
            "config_path": str(config_path),
            "config_sha256": _compute_config_sha256(base_cfg),
            "five_split": True,
            "v2_mode": True,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "sample_counts": sample_overrides,
            "targeted_eval_samples": targeted_eval_samples,
            "tasks": list(V2_BENCHMARK_TASKS),
            "models": list(V2_BASELINE_MODELS),
            "total_wall_sec": float(time.perf_counter() - t_suite_start),
            "peak_rss_mb": float(max([r["rss_mb"] for r in runs] + [get_rss_mb()])),
        },
        "v2_targets": V2_MANDATORY_TARGETS,
        "runs": runs,
    }
    _assert_finite(summary)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "baseline_summary.json"
    csv_path = out_root / "baseline_runs.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(flat_rows, csv_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VERA V2.0.1 CPU baseline suite.")
    parser.add_argument("--config", default="configs/v2_cpu_small.yaml")
    parser.add_argument("--output-dir", default="results/v2/v2.0.1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-samples", type=int, default=800)
    parser.add_argument("--eval-samples", type=int, default=200)
    parser.add_argument("--targeted-samples", type=int, default=128)
    args = parser.parse_args()

    run_v2_0_1_baseline(
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_samples=args.train_samples,
        evo_val_samples=args.eval_samples,
        hparam_val_samples=args.eval_samples,
        final_test_samples=args.eval_samples,
        ood_test_samples=args.eval_samples,
        targeted_eval_samples=args.targeted_samples,
    )


if __name__ == "__main__":
    main()
