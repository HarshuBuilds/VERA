"""Run VERA V2.0.2 CausalNode mechanism ablation and baseline comparison across Benchmarks A-E."""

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
from vera.models.baselines import StaticRecursiveModel
from vera.models.vera_model import VERAModel
from vera.utils.config import load_config
from vera.utils.profiling import (
    configure_cpu_threads,
    count_active_params,
    count_total_params,
    estimate_step_flops,
    get_rss_mb,
)
from vera.utils.seed import set_seed

V2_CAUSAL_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
)

CAUSAL_NODE_VARIANTS: dict[str, list[str]] = {
    "vera_causal_gated": ["low_rank_ffn", "causal_gated", "global_ctx_mix", "glu_mlp"],
    "vera_causal_gru": ["low_rank_ffn", "causal_gru", "global_ctx_mix", "glu_mlp"],
    "vera_causal_conv_scan": ["low_rank_ffn", "causal_conv_scan", "global_ctx_mix", "glu_mlp"],
    "vera_causal_bidir": ["low_rank_ffn", "causal_bidir", "global_ctx_mix", "glu_mlp"],
}

BASELINE_VARIANTS: dict[str, list[str] | None] = {
    "vera_v1_graph": ["low_rank_ffn", "token_conv_mix", "global_ctx_mix", "glu_mlp"],
    "static_recursive": None,
    "small_gru": None,
}

ALL_VARIANTS: tuple[str, ...] = (
    *CAUSAL_NODE_VARIANTS.keys(),
    *BASELINE_VARIANTS.keys(),
)

# Task-specific targeted evaluation lengths / operator-count token lengths
TARGET_LENGTH_EVALS: dict[str, tuple[tuple[str, str, int], ...]] = {
    "parity_cumulative": (("ood_L64", "ood_test", 64), ("ood_L128", "ood_test", 128)),
    "balanced_parens": (("ood_L64", "ood_test", 64), ("ood_L128", "ood_test", 128)),
    "sorting": (("ood_L32", "ood_test", 32), ("ood_L64", "ood_test", 64)),
    "sequence_copy_reverse": (("ood_L64", "ood_test", 64), ("ood_L128", "ood_test", 128)),
    # token length = 2 * num_ops + 1 => 3-op is 7 tokens, 5-op is 11 tokens
    "modular_arithmetic": (("id_3op", "final_test", 7), ("id_5op", "final_test", 11)),
}

V2_MANDATORY_TARGETS: dict[str, dict[str, float]] = {
    "parity_cumulative": {"ood_L64_exact_match": 0.95, "ood_L128_exact_match": 0.90},
    "balanced_parens": {"ood_L64_exact_match": 0.90, "ood_L128_exact_match": 0.80},
    "sorting": {"ood_L32_exact_match": 0.85, "ood_L64_exact_match": 0.75},
    "sequence_copy_reverse": {"ood_L64_exact_match": 0.95, "ood_L128_exact_match": 0.90},
    "modular_arithmetic": {"id_3op_exact_match": 0.90, "id_5op_exact_match": 0.80},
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


def _build_variant_model(variant_name: str, spec: Any, run_cfg: Any) -> tuple[Any, str | None]:
    """Instantiate a V2.0.2 variant with evolution disabled to isolate primitive mechanics."""
    if variant_name in CAUSAL_NODE_VARIANTS:
        init_types = list(CAUSAL_NODE_VARIANTS[variant_name])
        run_cfg.model.graph.init_node_types = init_types
        run_cfg.model.graph.allowed_node_types = init_types
        model = VERAModel.from_task_spec(
            spec, run_cfg, halting_mode=run_cfg.computation.halting_mode
        )
        return model, run_cfg.computation.halting_mode

    if variant_name == "vera_v1_graph":
        init_types = list(BASELINE_VARIANTS["vera_v1_graph"] or [])
        run_cfg.model.graph.init_node_types = init_types
        run_cfg.model.graph.allowed_node_types = init_types
        model = VERAModel.from_task_spec(
            spec, run_cfg, halting_mode=run_cfg.computation.halting_mode
        )
        return model, run_cfg.computation.halting_mode

    if variant_name in {"static_recursive", "small_gru"}:
        model, _ = _build_model_by_name(variant_name, spec, run_cfg)
        return model, None

    raise ValueError(f"Unknown V2.0.2 benchmark variant: {variant_name!r}")


def _compute_step_flops(model: Any, batch_tokens: int) -> int:
    """Compute per-step forward FLOPs using analytical VERAModel hook or fallback."""
    hook = getattr(model, "estimate_step_flops", None)
    if callable(hook):
        return int(hook(max(1, int(batch_tokens))))
    return int(estimate_step_flops(model, batch_tokens=max(1, int(batch_tokens)), steps=1.0))


def _evaluate_hparam_val(
    model: Any,
    task_name: str,
    cfg: Any,
    seed: int,
    evaluator: Evaluator,
    eval_halting_mode: str | None,
) -> dict[str, Any]:
    """Evaluate trained model on deterministic hparam_val split to capture EM and avg tokens."""
    spec = get_task_spec(task_name, profile=cfg.project.profile)
    ds = build_task_dataset(
        task_name=task_name,
        split="hparam_val",
        num_samples=cfg.data.hparam_val_samples,
        seed=seed,
        profile=cfg.project.profile,
        v2_mode=True,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_task_batch,
    )
    no_lat_eval = Evaluator(measure_latency=False)
    rep = no_lat_eval.evaluate(
        model=model,
        dataloader=loader,
        task_spec=spec,
        split="hparam_val",
        halting_mode=eval_halting_mode,
    )
    total_valid_tokens = sum(int(b.attention_mask.sum().item()) for b in loader)
    avg_tokens = max(1, round(total_valid_tokens / max(1, len(ds))))
    return {
        "primary_metric": float(rep.primary_metric),
        "exact_match": float(rep.exact_match),
        "loss": float(rep.loss),
        "mean_steps": float(rep.mean_steps),
        "avg_tokens_per_sample": int(avg_tokens),
        "dataset_sha256": ds.manifest.dataset_sha256 if ds.manifest else "",
    }


def _evaluate_targeted_splits(
    model: Any,
    task_name: str,
    cfg: Any,
    seed: int,
    evaluator: Evaluator,
    eval_samples: int,
    eval_halting_mode: str | None,
) -> dict[str, dict[str, Any]]:
    """Evaluate trained model at Benchmark A-E targeted lengths / operator counts."""
    targets = TARGET_LENGTH_EVALS.get(task_name, ())
    if not targets:
        return {}

    spec = get_task_spec(task_name, profile=cfg.project.profile)
    is_recursive = isinstance(model, (VERAModel, StaticRecursiveModel))
    no_lat_eval = Evaluator(measure_latency=False)
    results: dict[str, dict[str, Any]] = {}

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
        rep = no_lat_eval.evaluate(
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


def _summarize_hparam_val_selection(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank evaluated CausalNode mechanisms strictly by hparam_val metrics (never final_test)."""
    causal_names = [v for v in CAUSAL_NODE_VARIANTS if any(r["variant"] == v for r in runs)]
    if not causal_names:
        return {
            "selection_split": "hparam_val",
            "winner_variant": None,
            "winner_mechanism": None,
            "runner_up_variant": None,
            "runner_up_mechanism": None,
            "ranking": [],
            "summary_by_variant": {},
        }
    per_variant: dict[str, dict[str, Any]] = {}

    for vname in causal_names:
        v_runs = [r for r in runs if r["variant"] == vname]
        n = max(1, len(v_runs))
        per_variant[vname] = {
            "mechanism": vname.replace("vera_", ""),
            "num_tasks": len(v_runs),
            "mean_hparam_val_primary_metric": sum(r["hparam_val_accuracy"] for r in v_runs) / n,
            "mean_hparam_val_exact_match": sum(r["hparam_val_exact_match"] for r in v_runs) / n,
            "mean_hparam_val_loss": sum(r["hparam_val_loss"] for r in v_runs) / n,
            "mean_active_params": sum(r["active_params"] for r in v_runs) / n,
            "mean_step_flops_per_token": sum(r["step_flops_per_token"] for r in v_runs) / n,
            "mean_latency_ms_per_sample": sum(r["latency_ms_per_sample"] for r in v_runs) / n,
            "mean_train_wall_sec": sum(r["train_wall_sec"] for r in v_runs) / n,
            "peak_rss_mb": max((r["rss_mb"] for r in v_runs), default=0.0),
            "task_hparam_val_primary_metric": {
                r["task"]: r["hparam_val_accuracy"] for r in v_runs
            },
            "task_hparam_val_exact_match": {
                r["task"]: r["hparam_val_exact_match"] for r in v_runs
            },
            "task_wins_hparam_val": 0,
        }

    for task_name in V2_CAUSAL_TASKS:
        task_runs = [r for r in runs if r["task"] == task_name and r["variant"] in causal_names]
        if not task_runs:
            continue
        best_run = max(
            task_runs,
            key=lambda r: (r["hparam_val_accuracy"], r["hparam_val_exact_match"], -r["hparam_val_loss"]),
        )
        per_variant[best_run["variant"]]["task_wins_hparam_val"] += 1

    ranked = sorted(
        causal_names,
        key=lambda v: (
            per_variant[v]["mean_hparam_val_primary_metric"],
            per_variant[v]["mean_hparam_val_exact_match"],
            -per_variant[v]["mean_hparam_val_loss"],
            -per_variant[v]["mean_latency_ms_per_sample"],
        ),
        reverse=True,
    )

    winner = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    return {
        "selection_split": "hparam_val",
        "criterion": (
            "Highest mean hparam_val primary_metric across Benchmarks A-E, "
            "tie-broken by mean hparam_val exact_match, lowest mean hparam_val loss, "
            "and lowest CPU latency."
        ),
        "winner_variant": winner,
        "winner_mechanism": winner.replace("vera_", ""),
        "runner_up_variant": runner_up,
        "runner_up_mechanism": runner_up.replace("vera_", "") if runner_up else None,
        "ranking": ranked,
        "summary_by_variant": per_variant,
    }


def run_v2_0_2_causal_bench(
    config_path: str | Path = "configs/v2_cpu_small.yaml",
    output_dir: str | Path = "results/v2/v2.0.2",
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 0.003,
    train_samples: int = 1000,
    evo_val_samples: int = 200,
    hparam_val_samples: int = 200,
    final_test_samples: int = 200,
    ood_test_samples: int = 200,
    targeted_eval_samples: int = 128,
    tasks: tuple[str, ...] = V2_CAUSAL_TASKS,
    variants: tuple[str, ...] = ALL_VARIANTS,
) -> dict[str, Any]:
    """Run controlled CausalNode mechanism ablation + baselines across Benchmarks A-E."""
    t_suite_start = time.perf_counter()
    base_cfg = load_config(config_path)
    configure_cpu_threads(base_cfg.runtime.num_threads, base_cfg.runtime.interop_threads)
    evaluator = Evaluator(measure_latency=True, latency_runs=4)

    sample_overrides = {
        "train": train_samples,
        "evo_val": evo_val_samples,
        "hparam_val": hparam_val_samples,
        "final_test": final_test_samples,
        "ood_test": ood_test_samples,
    }

    runs: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []

    for task_name in tasks:
        for variant_name in variants:
            t_run_start = time.perf_counter()
            run_cfg = _apply_overrides(
                base_cfg,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                sample_overrides=sample_overrides,
            )
            run_cfg.training.lr = float(lr)
            # Keep evolution disabled during the mechanism ablation to isolate the primitive cleanly.
            run_cfg.evolution.enabled = False

            set_seed(seed)
            spec = get_task_spec(task_name, profile=run_cfg.project.profile)
            model, eval_mode = _build_variant_model(variant_name, spec, run_cfg)

            rec = _execute_single_run(
                task_name=task_name,
                variant_name=variant_name,
                model=model,
                cfg=run_cfg,
                seed=seed,
                evaluator=evaluator,
                controller=None,
                tracker=None,
                eval_halting_mode=eval_mode,
                save_checkpoints=False,
            )

            hparam_info = _evaluate_hparam_val(
                model=model,
                task_name=task_name,
                cfg=run_cfg,
                seed=seed,
                evaluator=evaluator,
                eval_halting_mode=eval_mode,
            )
            targeted = _evaluate_targeted_splits(
                model=model,
                task_name=task_name,
                cfg=run_cfg,
                seed=seed,
                evaluator=evaluator,
                eval_samples=targeted_eval_samples,
                eval_halting_mode=eval_mode,
            )

            total_params = count_total_params(model)
            active_params = count_active_params(model)
            avg_tokens = hparam_info["avg_tokens_per_sample"]
            step_flops_1tok = _compute_step_flops(model, batch_tokens=1)
            step_flops_sample = _compute_step_flops(model, batch_tokens=avg_tokens)
            run_wall_sec = float(time.perf_counter() - t_run_start)

            rec["total_params"] = int(total_params)
            rec["active_params"] = int(active_params)
            rec["evolution_enabled"] = False
            rec["init_node_types"] = (
                list(run_cfg.model.graph.init_node_types)
                if isinstance(model, VERAModel)
                else []
            )
            rec["hparam_val_accuracy"] = hparam_info["primary_metric"]
            rec["hparam_val_exact_match"] = hparam_info["exact_match"]
            rec["hparam_val_loss"] = hparam_info["loss"]
            rec["avg_tokens_per_sample"] = int(avg_tokens)
            rec["step_flops_per_token"] = int(step_flops_1tok)
            rec["step_flops_per_sample"] = int(step_flops_sample)
            rec["run_wall_sec"] = run_wall_sec
            rec["targeted_evals"] = targeted
            rec["v2_targets"] = V2_MANDATORY_TARGETS.get(task_name, {})
            runs.append(rec)

            flat = {
                "task": task_name,
                "variant": variant_name,
                "seed": seed,
                "vera_version": rec["vera_version"],
                "evolution_enabled": False,
                "active_params": active_params,
                "total_params": total_params,
                "init_nodes": rec["init_nodes"],
                "final_nodes": rec["final_nodes"],
                "best_epoch": rec["best_epoch"],
                "hparam_val_loss": rec["hparam_val_loss"],
                "hparam_val_accuracy": rec["hparam_val_accuracy"],
                "hparam_val_exact_match": rec["hparam_val_exact_match"],
                "final_test_loss": rec["test_loss"],
                "final_test_accuracy": rec["test_accuracy"],
                "final_test_exact_match": rec["test_exact_match"],
                "ood_test_accuracy": rec["ood_accuracy"],
                "ood_test_exact_match": rec["ood_exact_match"],
                "ood_L32_exact_match": targeted.get("ood_L32", {}).get("exact_match"),
                "ood_L64_exact_match": targeted.get("ood_L64", {}).get("exact_match"),
                "ood_L128_exact_match": targeted.get("ood_L128", {}).get("exact_match"),
                "id_3op_exact_match": targeted.get("id_3op", {}).get("exact_match"),
                "id_5op_exact_match": targeted.get("id_5op", {}).get("exact_match"),
                "mean_steps": rec["mean_steps"],
                "compute_savings_vs_tmax": rec["compute_savings_vs_tmax"],
                "step_flops_per_token": step_flops_1tok,
                "step_flops_per_sample": step_flops_sample,
                "eval_est_flops": rec["est_flops"],
                "latency_ms_per_sample": rec["latency_ms_per_sample"],
                "rss_mb": rec["rss_mb"],
                "train_wall_sec": rec["train_wall_sec"],
                "run_wall_sec": run_wall_sec,
                "dataset_sha256": rec["dataset_sha256"],
            }
            flat_rows.append(flat)
            print(
                f"[V2.0.2] {task_name:22s} | {variant_name:22s} | "
                f"hval_acc={rec['hparam_val_accuracy']:.4f} | hval_em={rec['hparam_val_exact_match']:.4f} | "
                f"test_acc={rec['test_accuracy']:.4f} | test_em={rec['test_exact_match']:.4f} | "
                f"ood_em={rec['ood_exact_match']:.4f} | params={active_params} | "
                f"step_flops={step_flops_sample} | lat={rec['latency_ms_per_sample']:.3f}ms | "
                f"wall={rec['train_wall_sec']:.1f}s",
                flush=True,
            )

    selection = _summarize_hparam_val_selection(runs)
    summary = {
        "metadata": {
            "milestone": "V2.0.2",
            "vera_version": vera.__version__,
            "git_sha": _get_git_sha(),
            "profile": base_cfg.project.profile,
            "config_path": str(config_path),
            "config_sha256": _compute_config_sha256(base_cfg),
            "five_split": True,
            "v2_mode": True,
            "evolution_enabled": False,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": float(lr),
            "sample_counts": sample_overrides,
            "targeted_eval_samples": targeted_eval_samples,
            "tasks": list(tasks),
            "variants": list(variants),
            "total_wall_sec": float(time.perf_counter() - t_suite_start),
            "peak_rss_mb": float(max([r["rss_mb"] for r in runs] + [get_rss_mb()])),
        },
        "selection": selection,
        "v2_targets": V2_MANDATORY_TARGETS,
        "runs": runs,
    }
    _assert_finite(summary)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "causal_comparison.json"
    csv_path = out_root / "causal_comparison.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(flat_rows, csv_path)

    print(
        f"\n[V2.0.2] Selection (hparam_val): winner={selection['winner_variant']} "
        f"(runner_up={selection['runner_up_variant']}) | total_wall={summary['metadata']['total_wall_sec']:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run VERA V2.0.2 CausalNode mechanism ablation across Benchmarks A-E."
    )
    parser.add_argument("--config", default="configs/v2_cpu_small.yaml")
    parser.add_argument("--output-dir", default="results/v2/v2.0.2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--eval-samples", type=int, default=200)
    parser.add_argument("--targeted-samples", type=int, default=128)
    parser.add_argument("--tasks", nargs="+", default=list(V2_CAUSAL_TASKS))
    parser.add_argument("--variants", nargs="+", default=list(ALL_VARIANTS))
    args = parser.parse_args()

    run_v2_0_2_causal_bench(
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        train_samples=args.train_samples,
        evo_val_samples=args.eval_samples,
        hparam_val_samples=args.eval_samples,
        final_test_samples=args.eval_samples,
        ood_test_samples=args.eval_samples,
        targeted_eval_samples=args.targeted_samples,
        tasks=tuple(args.tasks),
        variants=tuple(args.variants),
    )


if __name__ == "__main__":
    main()
