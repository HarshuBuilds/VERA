"""Run VERA V2.0.4 adaptive halting benchmark across Benchmarks A-F on CPU."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

import vera
from vera.computation.halting import HaltingMode
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation.benchmarks import (
    _apply_overrides,
    _compute_config_sha256,
    _extract_dataset_manifests,
    _get_git_sha,
)
from vera.evaluation.evaluator import EvalReport, Evaluator
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import (
    configure_cpu_threads,
    count_active_params,
    count_total_params,
    get_rss_mb,
)
from vera.utils.seed import set_seed

V2_HALTING_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "grid_symbolic",
)

ALL_HALTING_MODES: tuple[str, ...] = (
    HaltingMode.FIXED.value,
    HaltingMode.CONVERGENCE.value,
    HaltingMode.PONDER.value,
    HaltingMode.HYBRID.value,
    HaltingMode.CONFIDENCE.value,
)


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


def _train_model_for_task(
    task_name: str,
    cfg: VERAConfig,
    seed: int,
    train_halting_mode: str,
    eval_halting_mode: str,
    loaders: dict[str, DataLoader[Any]],
    dataset_manifests: dict[str, Any],
) -> tuple[VERAModel, dict[str, Any]]:
    """Train one VERAModel on `train` using `hparam_val` for best.pt selection."""
    set_seed(seed)
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)
    spec = get_task_spec(task_name, profile=cfg.project.profile)

    run_cfg = copy.deepcopy(cfg)
    run_cfg.evolution.enabled = False
    run_cfg.computation.halting_mode = train_halting_mode

    model = VERAModel.from_task_spec(spec, run_cfg, halting_mode=train_halting_mode)
    with tempfile.TemporaryDirectory(prefix=f"vera_v204_{train_halting_mode}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            run_cfg,
            epochs=run_cfg.training.epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"{task_name}_{train_halting_mode}_s{seed}",
            save_checkpoints=True,
            save_json_logs=False,
            measure_eval_latency=False,
            eval_halting_mode=eval_halting_mode,
        )
        trainer = Trainer(
            model=model,
            task_spec=spec,
            config=run_cfg,
            train_config=train_cfg,
        )
        trainer.dataset_manifests = dataset_manifests

        t0 = time.perf_counter()
        metrics = trainer.fit(
            train_loader=loaders["train"],
            val_loader=loaders["hparam_val"],
            epochs=run_cfg.training.epochs,
        )
        train_wall_sec = float(time.perf_counter() - t0)

        if metrics.best_checkpoint_path and Path(metrics.best_checkpoint_path).is_file():
            load_checkpoint(
                metrics.best_checkpoint_path,
                model=model,
                restore_rng=False,
                map_location=trainer.device,
            )

    train_info = {
        "best_epoch": int(metrics.best_epoch),
        "best_val_loss": float(metrics.best_val_loss),
        "best_val_metric": float(metrics.best_val_metric),
        "train_wall_sec": train_wall_sec,
        "peak_rss_mb": float(metrics.peak_rss_mb),
    }
    return model, train_info


def _run_task_halting_benchmark(
    task_name: str,
    cfg: VERAConfig,
    seed: int,
    evaluator: Evaluator,
    train_mode: str,
    compare_fixed_trained: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Train adaptive model (and optional fixed reference) and evaluate all 5 halting modes."""
    spec = get_task_spec(task_name, profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        task_name=task_name,
        config=cfg,
        seed=seed,
        ood=True,
        five_split=True,
        v2_mode=True,
    )
    dataset_manifests = _extract_dataset_manifests(loaders)
    dataset_splits_sha256 = {
        split_k: str(info.get("dataset_sha256", ""))
        for split_k, info in dataset_manifests.items()
    }
    dataset_sha256 = dataset_splits_sha256.get("final_test", "")
    config_sha256 = _compute_config_sha256(cfg)
    git_sha = _get_git_sha()

    adaptive_model, adaptive_train_info = _train_model_for_task(
        task_name=task_name,
        cfg=cfg,
        seed=seed,
        train_halting_mode=train_mode,
        eval_halting_mode="fixed",
        loaders=loaders,
        dataset_manifests=dataset_manifests,
    )

    fixed_trained_ref: dict[str, Any] | None = None
    if compare_fixed_trained:
        fixed_model, fixed_train_info = _train_model_for_task(
            task_name=task_name,
            cfg=cfg,
            seed=seed,
            train_halting_mode=HaltingMode.FIXED.value,
            eval_halting_mode=HaltingMode.FIXED.value,
            loaders=loaders,
            dataset_manifests=dataset_manifests,
        )
        f_hval = evaluator.evaluate(
            fixed_model, loaders["hparam_val"], spec, split="hparam_val", halting_mode="fixed"
        )
        f_test = evaluator.evaluate(
            fixed_model, loaders["final_test"], spec, split="final_test", halting_mode="fixed"
        )
        f_ood = evaluator.evaluate(
            fixed_model,
            loaders["ood_test"],
            spec,
            split="ood_test",
            t_max_override=cfg.computation.ood_t_max,
            halting_mode="fixed",
        )
        fixed_trained_ref = {
            "task": task_name,
            "best_epoch": fixed_train_info["best_epoch"],
            "train_wall_sec": fixed_train_info["train_wall_sec"],
            "hparam_val_accuracy": float(f_hval.primary_metric),
            "hparam_val_exact_match": float(f_hval.exact_match),
            "hparam_val_loss": float(f_hval.loss),
            "hparam_val_latency_ms_per_sample": float(f_hval.latency_ms_per_sample),
            "final_test_accuracy": float(f_test.primary_metric),
            "final_test_exact_match": float(f_test.exact_match),
            "final_test_loss": float(f_test.loss),
            "final_test_latency_ms_per_sample": float(f_test.latency_ms_per_sample),
            "ood_test_accuracy": float(f_ood.primary_metric),
            "ood_test_exact_match": float(f_ood.exact_match),
        }

    eval_reports: dict[str, tuple[EvalReport, EvalReport, EvalReport]] = {}
    for mode in ALL_HALTING_MODES:
        hval_rep = evaluator.evaluate(
            adaptive_model, loaders["hparam_val"], spec, split="hparam_val", halting_mode=mode
        )
        test_rep = evaluator.evaluate(
            adaptive_model, loaders["final_test"], spec, split="final_test", halting_mode=mode
        )
        ood_rep = evaluator.evaluate(
            adaptive_model,
            loaders["ood_test"],
            spec,
            split="ood_test",
            t_max_override=cfg.computation.ood_t_max,
            halting_mode=mode,
        )
        eval_reports[mode] = (hval_rep, test_rep, ood_rep)

    base_hval, base_test, base_ood = eval_reports[HaltingMode.FIXED.value]
    active_params = count_active_params(adaptive_model)
    total_params = count_total_params(adaptive_model)

    run_records: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []

    for mode in ALL_HALTING_MODES:
        hval_rep, test_rep, ood_rep = eval_reports[mode]
        hval_sav_pct = float(hval_rep.compute_savings_vs_tmax * 100.0)
        test_sav_pct = float(test_rep.compute_savings_vs_tmax * 100.0)
        ood_sav_pct = float(ood_rep.compute_savings_vs_tmax * 100.0)

        hval_acc_delta_pt = float((hval_rep.primary_metric - base_hval.primary_metric) * 100.0)
        test_acc_delta_pt = float((test_rep.primary_metric - base_test.primary_metric) * 100.0)
        hval_em_delta_pt = float((hval_rep.exact_match - base_hval.exact_match) * 100.0)
        test_em_delta_pt = float((test_rep.exact_match - base_test.exact_match) * 100.0)

        hval_acc_delta_trained_pt = (
            float((hval_rep.primary_metric - fixed_trained_ref["hparam_val_accuracy"]) * 100.0)
            if fixed_trained_ref is not None
            else hval_acc_delta_pt
        )
        test_acc_delta_trained_pt = (
            float((test_rep.primary_metric - fixed_trained_ref["final_test_accuracy"]) * 100.0)
            if fixed_trained_ref is not None
            else test_acc_delta_pt
        )

        target_pass_hval = bool(hval_sav_pct >= 15.0 and hval_acc_delta_pt >= -1.0)
        target_pass_test = bool(test_sav_pct >= 15.0 and test_acc_delta_pt >= -1.0)

        peak_rss = float(
            max(
                adaptive_train_info["peak_rss_mb"],
                hval_rep.peak_rss_mb,
                test_rep.peak_rss_mb,
                ood_rep.peak_rss_mb,
                get_rss_mb(),
            )
        )

        record: dict[str, Any] = {
            "task": task_name,
            "halting_mode": mode,
            "train_mode": train_mode,
            "seed": int(seed),
            "vera_version": vera.__version__,
            "git_sha": git_sha,
            "config_sha256": config_sha256,
            "dataset_sha256": dataset_sha256,
            "dataset_splits_sha256": dataset_splits_sha256,
            "five_split": True,
            "best_epoch": int(adaptive_train_info["best_epoch"]),
            "train_wall_sec": float(adaptive_train_info["train_wall_sec"]),
            "active_params": int(active_params),
            "total_params": int(total_params),
            "t_min": int(cfg.computation.t_min),
            "t_max": int(cfg.computation.t_max),
            "ood_t_max": int(cfg.computation.ood_t_max),
            "hparam_val_loss": float(hval_rep.loss),
            "hparam_val_accuracy": float(hval_rep.primary_metric),
            "hparam_val_exact_match": float(hval_rep.exact_match),
            "hparam_val_mean_steps": float(hval_rep.mean_steps),
            "hparam_val_std_steps": float(hval_rep.std_steps),
            "hparam_val_compute_savings_pct": hval_sav_pct,
            "hparam_val_acc_delta_vs_fixed_pt": hval_acc_delta_pt,
            "hparam_val_em_delta_vs_fixed_pt": hval_em_delta_pt,
            "hparam_val_acc_delta_vs_fixed_trained_pt": hval_acc_delta_trained_pt,
            "hparam_val_latency_ms_per_sample": float(hval_rep.latency_ms_per_sample),
            "hparam_val_steps_histogram": {
                str(k): int(v) for k, v in hval_rep.steps_histogram.items()
            },
            "final_test_loss": float(test_rep.loss),
            "final_test_accuracy": float(test_rep.primary_metric),
            "final_test_exact_match": float(test_rep.exact_match),
            "final_test_mean_steps": float(test_rep.mean_steps),
            "final_test_std_steps": float(test_rep.std_steps),
            "final_test_compute_savings_pct": test_sav_pct,
            "final_test_acc_delta_vs_fixed_pt": test_acc_delta_pt,
            "final_test_em_delta_vs_fixed_pt": test_em_delta_pt,
            "final_test_acc_delta_vs_fixed_trained_pt": test_acc_delta_trained_pt,
            "final_test_latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
            "final_test_est_flops": int(test_rep.est_flops),
            "final_test_steps_histogram": {
                str(k): int(v) for k, v in test_rep.steps_histogram.items()
            },
            "ood_test_loss": float(ood_rep.loss),
            "ood_test_accuracy": float(ood_rep.primary_metric),
            "ood_test_exact_match": float(ood_rep.exact_match),
            "ood_test_mean_steps": float(ood_rep.mean_steps),
            "ood_test_compute_savings_pct": ood_sav_pct,
            "target_pass_hparam_val": target_pass_hval,
            "target_pass_final_test": target_pass_test,
            "peak_rss_mb": peak_rss,
        }
        flat_row: dict[str, Any] = {
            "task": task_name,
            "halting_mode": mode,
            "train_mode": train_mode,
            "seed": int(seed),
            "vera_version": vera.__version__,
            "best_epoch": int(adaptive_train_info["best_epoch"]),
            "active_params": int(active_params),
            "t_min": int(cfg.computation.t_min),
            "t_max": int(cfg.computation.t_max),
            "hparam_val_loss": float(hval_rep.loss),
            "hparam_val_accuracy": float(hval_rep.primary_metric),
            "hparam_val_exact_match": float(hval_rep.exact_match),
            "hparam_val_mean_steps": float(hval_rep.mean_steps),
            "hparam_val_compute_savings_pct": hval_sav_pct,
            "hparam_val_acc_delta_vs_fixed_pt": hval_acc_delta_pt,
            "hparam_val_acc_delta_vs_fixed_trained_pt": hval_acc_delta_trained_pt,
            "hparam_val_latency_ms_per_sample": float(hval_rep.latency_ms_per_sample),
            "final_test_loss": float(test_rep.loss),
            "final_test_accuracy": float(test_rep.primary_metric),
            "final_test_exact_match": float(test_rep.exact_match),
            "final_test_mean_steps": float(test_rep.mean_steps),
            "final_test_compute_savings_pct": test_sav_pct,
            "final_test_acc_delta_vs_fixed_pt": test_acc_delta_pt,
            "final_test_acc_delta_vs_fixed_trained_pt": test_acc_delta_trained_pt,
            "final_test_latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
            "final_test_est_flops": int(test_rep.est_flops),
            "ood_test_accuracy": float(ood_rep.primary_metric),
            "ood_test_exact_match": float(ood_rep.exact_match),
            "ood_test_mean_steps": float(ood_rep.mean_steps),
            "ood_test_compute_savings_pct": ood_sav_pct,
            "target_pass_hparam_val": target_pass_hval,
            "target_pass_final_test": target_pass_test,
            "peak_rss_mb": peak_rss,
            "dataset_sha256": dataset_sha256,
        }
        run_records.append(record)
        flat_rows.append(flat_row)

    task_meta = {
        "task": task_name,
        "train_info": adaptive_train_info,
        "fixed_trained_reference": fixed_trained_ref,
    }
    return run_records, flat_rows, task_meta


def _summarize_by_mode(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate savings, accuracy deltas, latency, and target checks per halting mode."""
    summary: dict[str, Any] = {}
    for mode in ALL_HALTING_MODES:
        rows = [r for r in records if r["halting_mode"] == mode]
        if not rows:
            continue
        n = len(rows)
        hval_pass_tasks = [r["task"] for r in rows if r["target_pass_hparam_val"]]
        test_pass_tasks = [r["task"] for r in rows if r["target_pass_final_test"]]
        summary[mode] = {
            "num_tasks": n,
            "hparam_val_mean_accuracy": sum(r["hparam_val_accuracy"] for r in rows) / n,
            "hparam_val_mean_exact_match": sum(r["hparam_val_exact_match"] for r in rows) / n,
            "hparam_val_mean_steps": sum(r["hparam_val_mean_steps"] for r in rows) / n,
            "hparam_val_mean_savings_pct": sum(r["hparam_val_compute_savings_pct"] for r in rows) / n,
            "hparam_val_mean_acc_delta_pt": sum(r["hparam_val_acc_delta_vs_fixed_pt"] for r in rows) / n,
            "hparam_val_mean_latency_ms": sum(r["hparam_val_latency_ms_per_sample"] for r in rows) / n,
            "final_test_mean_accuracy": sum(r["final_test_accuracy"] for r in rows) / n,
            "final_test_mean_exact_match": sum(r["final_test_exact_match"] for r in rows) / n,
            "final_test_mean_steps": sum(r["final_test_mean_steps"] for r in rows) / n,
            "final_test_mean_savings_pct": sum(r["final_test_compute_savings_pct"] for r in rows) / n,
            "final_test_mean_acc_delta_pt": sum(r["final_test_acc_delta_vs_fixed_pt"] for r in rows) / n,
            "final_test_mean_latency_ms": sum(r["final_test_latency_ms_per_sample"] for r in rows) / n,
            "ood_test_mean_accuracy": sum(r["ood_test_accuracy"] for r in rows) / n,
            "ood_test_mean_steps": sum(r["ood_test_mean_steps"] for r in rows) / n,
            "ood_test_mean_savings_pct": sum(r["ood_test_compute_savings_pct"] for r in rows) / n,
            "tasks_passing_hparam_val": hval_pass_tasks,
            "num_tasks_passing_hparam_val": len(hval_pass_tasks),
            "target_met_hparam_val": len(hval_pass_tasks) >= 3,
            "tasks_passing_final_test": test_pass_tasks,
            "num_tasks_passing_final_test": len(test_pass_tasks),
            "target_met_final_test": len(test_pass_tasks) >= 3,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run VERA V2.0.4 adaptive halting comparison across Benchmarks A-F."
    )
    parser.add_argument("--config", type=str, default="configs/v2_cpu_small.yaml")
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/v2/v2.0.4/halting_comparison.json",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="results/v2/v2.0.4/halting_comparison.csv",
    )
    parser.add_argument("--tasks", nargs="+", default=list(V2_HALTING_TASKS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--train-samples", type=int, default=800)
    parser.add_argument("--val-samples", type=int, default=200)
    parser.add_argument("--evo-val-samples", type=int, default=200)
    parser.add_argument("--hparam-val-samples", type=int, default=200)
    parser.add_argument("--final-test-samples", type=int, default=200)
    parser.add_argument("--ood-test-samples", type=int, default=200)
    parser.add_argument(
        "--train-mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "ponder"],
    )
    parser.add_argument("--latency-runs", type=int, default=5)
    parser.add_argument("--no-measure-latency", action="store_true")
    parser.add_argument("--no-fixed-trained-ref", action="store_true")
    args = parser.parse_args()

    t_suite_start = time.perf_counter()
    base_cfg = load_config(args.config)
    sample_overrides = {
        "train": int(args.train_samples),
        "val": int(args.val_samples),
        "evo_val": int(args.evo_val_samples),
        "hparam_val": int(args.hparam_val_samples),
        "test": int(args.final_test_samples),
        "final_test": int(args.final_test_samples),
        "ood_test": int(args.ood_test_samples),
    }
    cfg = _apply_overrides(
        base_cfg,
        seed=int(args.seed),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        sample_overrides=sample_overrides,
    )
    cfg.training.lr = float(args.lr)
    cfg.evolution.enabled = False
    cfg.computation.multistep_supervision = True

    evaluator = Evaluator(
        measure_latency=not bool(args.no_measure_latency),
        latency_runs=int(args.latency_runs),
    )

    all_records: list[dict[str, Any]] = []
    all_flat_rows: list[dict[str, Any]] = []
    task_metadata: dict[str, Any] = {}

    for task_name in args.tasks:
        print(f"[V2.0.4] Running halting benchmark for task={task_name}...", flush=True)
        recs, rows, tmeta = _run_task_halting_benchmark(
            task_name=task_name,
            cfg=cfg,
            seed=int(args.seed),
            evaluator=evaluator,
            train_mode=str(args.train_mode),
            compare_fixed_trained=not bool(args.no_fixed_trained_ref),
        )
        all_records.extend(recs)
        all_flat_rows.extend(rows)
        task_metadata[task_name] = tmeta
        for r in recs:
            print(
                f"  {r['halting_mode']:11s} | hval: acc={r['hparam_val_accuracy']:.4f} "
                f"steps={r['hparam_val_mean_steps']:.2f} sav={r['hparam_val_compute_savings_pct']:5.1f}% "
                f"d_acc={r['hparam_val_acc_delta_vs_fixed_pt']:+5.2f}pt | "
                f"test: acc={r['final_test_accuracy']:.4f} steps={r['final_test_mean_steps']:.2f} "
                f"sav={r['final_test_compute_savings_pct']:5.1f}% "
                f"d_acc={r['final_test_acc_delta_vs_fixed_pt']:+5.2f}pt",
                flush=True,
            )

    mode_summary = _summarize_by_mode(all_records)
    suite_wall_sec = float(time.perf_counter() - t_suite_start)
    peak_rss_mb = float(
        max([r["peak_rss_mb"] for r in all_records] + [get_rss_mb()])
    )

    payload: dict[str, Any] = {
        "benchmark": "v2_0_4_halting_comparison",
        "vera_version": vera.__version__,
        "git_sha": _get_git_sha(),
        "config_path": str(args.config),
        "config_sha256": _compute_config_sha256(cfg),
        "seed": int(args.seed),
        "five_split": True,
        "protocol": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "train_mode": str(args.train_mode),
            "multistep_supervision": bool(cfg.computation.multistep_supervision),
            "evolution_enabled": bool(cfg.evolution.enabled),
            "samples": sample_overrides,
            "computation_config": {
                "halting_mode": str(cfg.computation.halting_mode),
                "t_min": int(cfg.computation.t_min),
                "t_max": int(cfg.computation.t_max),
                "ood_t_max": int(cfg.computation.ood_t_max),
                "eps_state": float(cfg.computation.eps_state),
                "eps_out": float(cfg.computation.eps_out),
                "patience": int(cfg.computation.patience),
                "ponder_prior_lambda": float(cfg.computation.ponder_prior_lambda),
                "ponder_beta": float(cfg.computation.ponder_beta),
                "ponder_cdf_threshold": float(cfg.computation.ponder_cdf_threshold),
                "confidence_threshold": float(cfg.computation.confidence_threshold),
                "decouple_step_embed": bool(cfg.computation.decouple_step_embed),
                "confidence_margin_threshold": float(cfg.computation.confidence_margin_threshold),
                "entropy_threshold": float(cfg.computation.entropy_threshold),
                "multistep_supervision": bool(cfg.computation.multistep_supervision),
                "multistep_weight": float(cfg.computation.multistep_weight),
            },
            "target_criteria": {
                "min_compute_savings_pct": 15.0,
                "min_tasks_passing": 3,
                "max_acc_drop_pct_pt": 1.0,
            },
        },
        "suite_wall_sec": suite_wall_sec,
        "peak_rss_mb": peak_rss_mb,
        "mode_summary": mode_summary,
        "task_metadata": task_metadata,
        "runs": all_records,
    }
    _assert_finite(payload)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_csv = Path(args.output_csv)
    _write_csv(all_flat_rows, out_csv)

    print(
        f"[V2.0.4] Completed {len(all_records)} evaluations across {len(args.tasks)} tasks "
        f"in {suite_wall_sec:.1f}s (peak RSS {peak_rss_mb:.2f} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
