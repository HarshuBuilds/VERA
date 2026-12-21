"""Run VERA V2.0.5 difficulty-aware curriculum & OOD L=128 benchmark across A-F on CPU."""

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
from vera.data.base import collate_task_batch
from vera.data.tasks import build_task_dataloaders, build_task_dataset, get_task_spec
from vera.evaluation.benchmarks import (
    _apply_overrides,
    _compute_config_sha256,
    _extract_dataset_manifests,
    _get_git_sha,
)
from vera.evaluation.evaluator import Evaluator
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint
from vera.training.curriculum import CurriculumScheduler
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import (
    configure_cpu_threads,
    count_active_params,
    count_total_params,
    get_rss_mb,
)
from vera.utils.seed import set_seed

V2_CURRICULUM_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "grid_symbolic",
)

OOD_SWEEP_SPECS: dict[str, list[dict[str, Any]]] = {
    "parity_cumulative": [
        {"label": f"L={length}", "split": "ood_test", "length_override": length, "ood_t_max": True}
        for length in (20, 28, 36, 48, 64, 96, 128)
    ],
    "balanced_parens": [
        {"label": f"L={length}", "split": "ood_test", "length_override": length, "ood_t_max": True}
        for length in (32, 48, 64, 96, 128)
    ],
    "sorting": [
        {"label": f"L={length}", "split": "ood_test", "length_override": length, "ood_t_max": True}
        for length in (24, 32, 48, 64)
    ],
    "sequence_copy_reverse": [
        {"label": f"L={length}", "split": "ood_test", "length_override": length, "ood_t_max": True}
        for length in (48, 64, 96, 128)
    ],
    "modular_arithmetic": [
        {
            "label": f"{ops}-op",
            "split": "ood_test",
            "length_override": 2 * ops + 1,
            "num_ops": ops,
            "ood_t_max": True,
        }
        for ops in (3, 5, 6)
    ],
    "grid_symbolic": [
        {"label": "4x4", "split": "final_test", "grid_shape": (4, 4), "ood_t_max": False},
        {"label": "6x6", "split": "ood_test", "grid_shape": (6, 6), "ood_t_max": True},
    ],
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


def _count_curriculum_samples_and_steps(
    scheduler: CurriculumScheduler,
    train_dataset: Any,
    batch_size: int,
    stage_history: list[dict[str, Any]],
) -> tuple[int, int]:
    """Recompute exact samples seen and optimizer steps per epoch for a curriculum run."""
    total_samples = 0
    total_steps = 0
    for entry in stage_history:
        epoch = int(entry["epoch"])
        stage_idx = int(entry["stage"])
        replay_sched = CurriculumScheduler(
            task_name=scheduler.task_name,
            stages=scheduler.stages,
            replay_ratio=scheduler.replay_ratio,
            patience_epochs=scheduler.patience_epochs,
            min_stage_epochs=scheduler.min_stage_epochs,
            seed=scheduler.seed,
        )
        replay_sched.current_stage_idx = stage_idx
        loader = replay_sched.build_stage_dataloader(
            train_dataset,
            batch_size=batch_size,
            epoch=epoch,
            collate_fn=collate_task_batch,
        )
        n_samp = len(loader.dataset)
        total_samples += n_samp
        total_steps += len(loader)
    return total_samples, total_steps


def _build_ood_sweep_loaders(
    task_name: str,
    cfg: VERAConfig,
    seed: int,
    num_samples: int,
) -> list[tuple[dict[str, Any], DataLoader[Any], Any]]:
    """Build deterministic evaluation loaders for each OOD sweep point of a task."""
    sweep_items: list[tuple[dict[str, Any], DataLoader[Any], Any]] = []
    batch_size = int(cfg.training.batch_size)
    for idx, point in enumerate(OOD_SWEEP_SPECS[task_name]):
        ds = build_task_dataset(
            task_name=task_name,
            split=point["split"],
            num_samples=num_samples,
            seed=seed + 1000 + idx * 17,
            grid_shape=point.get("grid_shape"),
            profile=cfg.project.profile,
            v2_mode=True,
            length_override=point.get("length_override"),
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_task_batch,
        )
        sweep_items.append((point, loader, ds.spec))
    return sweep_items


def _train_and_eval_mode(
    task_name: str,
    training_mode: str,
    cfg: VERAConfig,
    seed: int,
    replay_ratio: float,
    loaders: dict[str, DataLoader[Any]],
    dataset_manifests: dict[str, Any],
    sweep_loaders: list[tuple[dict[str, Any], DataLoader[Any], Any]],
    evaluator: Evaluator,
    config_sha256: str,
    git_sha: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train one VERAModel (`shuffled` or `curriculum`) and evaluate ID + OOD sweep."""
    set_seed(seed)
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)
    spec = get_task_spec(task_name, profile=cfg.project.profile)

    run_cfg = copy.deepcopy(cfg)
    run_cfg.evolution.enabled = False
    halting_mode = run_cfg.computation.halting_mode

    model = VERAModel.from_task_spec(spec, run_cfg, halting_mode=halting_mode)
    scheduler = (
        CurriculumScheduler(task_name=task_name, replay_ratio=replay_ratio, seed=seed)
        if training_mode == "curriculum"
        else None
    )

    with tempfile.TemporaryDirectory(prefix=f"vera_v205_{training_mode}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            run_cfg,
            epochs=run_cfg.training.epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"{task_name}_{training_mode}_s{seed}",
            save_checkpoints=True,
            save_json_logs=False,
            measure_eval_latency=False,
            eval_halting_mode=halting_mode,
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
            evo_val_loader=loaders["evo_val"],
            epochs=run_cfg.training.epochs,
            curriculum_scheduler=scheduler,
        )
        train_wall_sec = float(time.perf_counter() - t0)

        if metrics.best_checkpoint_path and Path(metrics.best_checkpoint_path).is_file():
            load_checkpoint(
                metrics.best_checkpoint_path,
                model=model,
                restore_rng=False,
                map_location=trainer.device,
            )

    batch_size = int(run_cfg.training.batch_size)
    if scheduler is not None:
        samples_seen, opt_steps = _count_curriculum_samples_and_steps(
            scheduler=scheduler,
            train_dataset=loaders["train"].dataset,
            batch_size=batch_size,
            stage_history=metrics.curriculum_history,
        )
        stage_history = [dict(entry) for entry in metrics.curriculum_history]
        final_stage = int(scheduler.current_stage_idx)
    else:
        samples_seen = int(len(loaders["train"].dataset) * run_cfg.training.epochs)
        opt_steps = int(len(loaders["train"]) * run_cfg.training.epochs)
        stage_history = []
        final_stage = 0

    hval_rep = evaluator.evaluate(
        model, loaders["hparam_val"], spec, split="hparam_val", halting_mode=halting_mode
    )
    test_rep = evaluator.evaluate(
        model, loaders["final_test"], spec, split="final_test", halting_mode=halting_mode
    )
    ood_rep = evaluator.evaluate(
        model,
        loaders["ood_test"],
        spec,
        split="ood_test",
        t_max_override=run_cfg.computation.ood_t_max,
        halting_mode=halting_mode,
    )

    sweep_results: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    peak_rss = max(
        float(metrics.peak_rss_mb),
        float(hval_rep.peak_rss_mb),
        float(test_rep.peak_rss_mb),
        float(ood_rep.peak_rss_mb),
        float(get_rss_mb()),
    )

    active_params = count_active_params(model)
    total_params = count_total_params(model)
    dataset_splits_sha256 = {
        split_k: str(info.get("dataset_sha256", ""))
        for split_k, info in dataset_manifests.items()
    }

    for point, s_loader, s_spec in sweep_loaders:
        t_override = run_cfg.computation.ood_t_max if point["ood_t_max"] else None
        rep = evaluator.evaluate(
            model,
            s_loader,
            s_spec,
            split=point["split"],
            t_max_override=t_override,
            halting_mode=halting_mode,
        )
        peak_rss = max(peak_rss, float(rep.peak_rss_mb))
        sweep_entry: dict[str, Any] = {
            "label": point["label"],
            "split": point["split"],
            "length_override": point.get("length_override"),
            "num_ops": point.get("num_ops"),
            "grid_shape": list(point["grid_shape"]) if point.get("grid_shape") else None,
            "t_max_used": int(t_override if t_override is not None else run_cfg.computation.t_max),
            "primary_metric_name": s_spec.primary_metric,
            "primary_metric": float(rep.primary_metric),
            "exact_match": float(rep.exact_match),
            "loss": float(rep.loss),
            "mean_steps": float(rep.mean_steps),
            "compute_savings_pct": float(rep.compute_savings_vs_tmax * 100.0),
            "latency_ms_per_sample": float(rep.latency_ms_per_sample),
            "dataset_sha256": str(getattr(s_loader.dataset.manifest, "dataset_sha256", "")),
        }
        sweep_results.append(sweep_entry)
        flat_rows.append(
            {
                "task": task_name,
                "training_mode": training_mode,
                "halting_mode": halting_mode,
                "eval_type": "ood_sweep",
                "eval_label": point["label"],
                "split": point["split"],
                "primary_metric_name": s_spec.primary_metric,
                "primary_metric": round(float(rep.primary_metric), 6),
                "exact_match": round(float(rep.exact_match), 6),
                "loss": round(float(rep.loss), 6),
                "mean_steps": round(float(rep.mean_steps), 4),
                "compute_savings_pct": round(float(rep.compute_savings_vs_tmax * 100.0), 4),
                "latency_ms_per_sample": round(float(rep.latency_ms_per_sample), 4),
                "best_epoch": int(metrics.best_epoch),
                "epochs": int(run_cfg.training.epochs),
                "samples_seen": int(samples_seen),
                "optimizer_steps": int(opt_steps),
                "final_stage": int(final_stage),
                "train_wall_sec": round(train_wall_sec, 4),
                "active_params": int(active_params),
                "peak_rss_mb": round(peak_rss, 2),
                "seed": int(seed),
            }
        )

    for eval_label, rep in (
        ("hparam_val", hval_rep),
        ("final_test", test_rep),
        ("ood_test", ood_rep),
    ):
        flat_rows.append(
            {
                "task": task_name,
                "training_mode": training_mode,
                "halting_mode": halting_mode,
                "eval_type": "standard_split",
                "eval_label": eval_label,
                "split": eval_label,
                "primary_metric_name": spec.primary_metric,
                "primary_metric": round(float(rep.primary_metric), 6),
                "exact_match": round(float(rep.exact_match), 6),
                "loss": round(float(rep.loss), 6),
                "mean_steps": round(float(rep.mean_steps), 4),
                "compute_savings_pct": round(float(rep.compute_savings_vs_tmax * 100.0), 4),
                "latency_ms_per_sample": round(float(rep.latency_ms_per_sample), 4),
                "best_epoch": int(metrics.best_epoch),
                "epochs": int(run_cfg.training.epochs),
                "samples_seen": int(samples_seen),
                "optimizer_steps": int(opt_steps),
                "final_stage": int(final_stage),
                "train_wall_sec": round(train_wall_sec, 4),
                "active_params": int(active_params),
                "peak_rss_mb": round(peak_rss, 2),
                "seed": int(seed),
            }
        )

    run_record: dict[str, Any] = {
        "task": task_name,
        "training_mode": training_mode,
        "halting_mode": halting_mode,
        "replay_ratio": float(replay_ratio) if training_mode == "curriculum" else 0.0,
        "seed": int(seed),
        "vera_version": vera.__version__,
        "git_sha": git_sha,
        "config_sha256": config_sha256,
        "dataset_splits_sha256": dataset_splits_sha256,
        "five_split": True,
        "epochs": int(run_cfg.training.epochs),
        "best_epoch": int(metrics.best_epoch),
        "samples_seen": int(samples_seen),
        "optimizer_steps": int(opt_steps),
        "final_stage": int(final_stage),
        "stage_history": stage_history,
        "train_wall_sec": train_wall_sec,
        "active_params": int(active_params),
        "total_params": int(total_params),
        "peak_rss_mb": peak_rss,
        "primary_metric_name": spec.primary_metric,
        "hparam_val": {
            "primary_metric": float(hval_rep.primary_metric),
            "exact_match": float(hval_rep.exact_match),
            "loss": float(hval_rep.loss),
            "mean_steps": float(hval_rep.mean_steps),
            "compute_savings_pct": float(hval_rep.compute_savings_vs_tmax * 100.0),
            "latency_ms_per_sample": float(hval_rep.latency_ms_per_sample),
        },
        "final_test": {
            "primary_metric": float(test_rep.primary_metric),
            "exact_match": float(test_rep.exact_match),
            "loss": float(test_rep.loss),
            "mean_steps": float(test_rep.mean_steps),
            "compute_savings_pct": float(test_rep.compute_savings_vs_tmax * 100.0),
            "latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
        },
        "ood_test": {
            "primary_metric": float(ood_rep.primary_metric),
            "exact_match": float(ood_rep.exact_match),
            "loss": float(ood_rep.loss),
            "mean_steps": float(ood_rep.mean_steps),
            "compute_savings_pct": float(ood_rep.compute_savings_vs_tmax * 100.0),
            "latency_ms_per_sample": float(ood_rep.latency_ms_per_sample),
        },
        "ood_sweep": sweep_results,
    }
    return run_record, flat_rows


def _build_comparison_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in runs:
        by_task.setdefault(rec["task"], {})[rec["training_mode"]] = rec

    task_deltas: dict[str, dict[str, Any]] = {}
    for task_name in V2_CURRICULUM_TASKS:
        if task_name not in by_task:
            continue
        pair = by_task[task_name]
        if "shuffled" not in pair or "curriculum" not in pair:
            continue
        sh = pair["shuffled"]
        cu = pair["curriculum"]
        task_deltas[task_name] = {
            "hparam_val_primary_delta_pt": (
                cu["hparam_val"]["primary_metric"] - sh["hparam_val"]["primary_metric"]
            )
            * 100.0,
            "final_test_primary_delta_pt": (
                cu["final_test"]["primary_metric"] - sh["final_test"]["primary_metric"]
            )
            * 100.0,
            "final_test_em_delta_pt": (
                cu["final_test"]["exact_match"] - sh["final_test"]["exact_match"]
            )
            * 100.0,
            "ood_test_primary_delta_pt": (
                cu["ood_test"]["primary_metric"] - sh["ood_test"]["primary_metric"]
            )
            * 100.0,
            "samples_seen_ratio": (
                cu["samples_seen"] / sh["samples_seen"] if sh["samples_seen"] > 0 else 0.0
            ),
            "train_wall_ratio": (
                cu["train_wall_sec"] / sh["train_wall_sec"] if sh["train_wall_sec"] > 0 else 0.0
            ),
        }

    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    sh_runs = [r for r in runs if r["training_mode"] == "shuffled"]
    cu_runs = [r for r in runs if r["training_mode"] == "curriculum"]
    return {
        "mode_means": {
            "shuffled": {
                "hparam_val_primary": _mean([r["hparam_val"]["primary_metric"] for r in sh_runs]),
                "hparam_val_em": _mean([r["hparam_val"]["exact_match"] for r in sh_runs]),
                "final_test_primary": _mean([r["final_test"]["primary_metric"] for r in sh_runs]),
                "final_test_em": _mean([r["final_test"]["exact_match"] for r in sh_runs]),
                "ood_test_primary": _mean([r["ood_test"]["primary_metric"] for r in sh_runs]),
                "ood_test_em": _mean([r["ood_test"]["exact_match"] for r in sh_runs]),
                "mean_samples_seen": _mean([float(r["samples_seen"]) for r in sh_runs]),
                "mean_train_wall_sec": _mean([r["train_wall_sec"] for r in sh_runs]),
            },
            "curriculum": {
                "hparam_val_primary": _mean([r["hparam_val"]["primary_metric"] for r in cu_runs]),
                "hparam_val_em": _mean([r["hparam_val"]["exact_match"] for r in cu_runs]),
                "final_test_primary": _mean([r["final_test"]["primary_metric"] for r in cu_runs]),
                "final_test_em": _mean([r["final_test"]["exact_match"] for r in cu_runs]),
                "ood_test_primary": _mean([r["ood_test"]["primary_metric"] for r in cu_runs]),
                "ood_test_em": _mean([r["ood_test"]["exact_match"] for r in cu_runs]),
                "mean_samples_seen": _mean([float(r["samples_seen"]) for r in cu_runs]),
                "mean_train_wall_sec": _mean([r["train_wall_sec"] for r in cu_runs]),
            },
        },
        "task_deltas_curriculum_minus_shuffled": task_deltas,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VERA V2.0.5 curriculum vs shuffled & OOD L=128 benchmark."
    )
    parser.add_argument("--config", type=str, default="configs/v2_cpu_small.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--evo-val-samples", type=int, default=200)
    parser.add_argument("--hparam-val-samples", type=int, default=200)
    parser.add_argument("--final-test-samples", type=int, default=200)
    parser.add_argument("--ood-test-samples", type=int, default=200)
    parser.add_argument("--replay-ratio", type=float, default=0.20)
    parser.add_argument("--tasks", nargs="+", default=list(V2_CURRICULUM_TASKS))
    parser.add_argument(
        "--output-json", type=str, default="results/v2/v2.0.5/curriculum_comparison.json"
    )
    parser.add_argument(
        "--output-csv", type=str, default="results/v2/v2.0.5/curriculum_comparison.csv"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = _apply_overrides(
        cfg,
        {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "train_samples": args.train_samples,
            "evo_val_samples": args.evo_val_samples,
            "hparam_val_samples": args.hparam_val_samples,
            "final_test_samples": args.final_test_samples,
            "ood_test_samples": args.ood_test_samples,
        },
    )
    cfg.data.five_split = True
    cfg.data.v2_mode = True
    cfg.evolution.enabled = False

    config_sha256 = _compute_config_sha256(cfg)
    git_sha = _get_git_sha()
    evaluator = Evaluator()

    all_runs: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    suite_t0 = time.perf_counter()

    for task_name in args.tasks:
        if task_name not in V2_CURRICULUM_TASKS:
            raise ValueError(f"Unknown task {task_name!r}. Expected one of {V2_CURRICULUM_TASKS}.")
        print(f"\n=== [V2.0.5] Task: {task_name} ===", flush=True)
        loaders = build_task_dataloaders(
            task_name=task_name,
            config=cfg,
            seed=args.seed,
            ood=True,
            five_split=True,
            v2_mode=True,
        )
        dataset_manifests = _extract_dataset_manifests(loaders)
        sweep_loaders = _build_ood_sweep_loaders(
            task_name=task_name,
            cfg=cfg,
            seed=args.seed,
            num_samples=args.ood_test_samples,
        )

        for training_mode in ("shuffled", "curriculum"):
            t_run = time.perf_counter()
            record, rows = _train_and_eval_mode(
                task_name=task_name,
                training_mode=training_mode,
                cfg=cfg,
                seed=args.seed,
                replay_ratio=args.replay_ratio,
                loaders=loaders,
                dataset_manifests=dataset_manifests,
                sweep_loaders=sweep_loaders,
                evaluator=evaluator,
                config_sha256=config_sha256,
                git_sha=git_sha,
            )
            all_runs.append(record)
            all_rows.extend(rows)
            elapsed = time.perf_counter() - t_run
            print(
                f"  [{training_mode:10s}] hval={record['hparam_val']['primary_metric']:.4f} "
                f"test={record['final_test']['primary_metric']:.4f} "
                f"em={record['final_test']['exact_match']:.4f} "
                f"ood={record['ood_test']['primary_metric']:.4f} "
                f"samples={record['samples_seen']} steps={record['optimizer_steps']} "
                f"stage={record['final_stage']} ({elapsed:.1f}s)",
                flush=True,
            )

    suite_wall_sec = float(time.perf_counter() - suite_t0)
    peak_rss_mb = max((r["peak_rss_mb"] for r in all_runs), default=float(get_rss_mb()))
    summary = _build_comparison_summary(all_runs)

    payload: dict[str, Any] = {
        "benchmark": "v2.0.5_curriculum_and_ood_sweep",
        "vera_version": vera.__version__,
        "git_sha": git_sha,
        "config_path": args.config,
        "config_sha256": config_sha256,
        "protocol": {
            "five_split": True,
            "v2_mode": True,
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "samples": {
                "train": int(args.train_samples),
                "evo_val": int(args.evo_val_samples),
                "hparam_val": int(args.hparam_val_samples),
                "final_test": int(args.final_test_samples),
                "ood_test": int(args.ood_test_samples),
            },
            "halting_mode": cfg.computation.halting_mode,
            "t_min": int(cfg.computation.t_min),
            "t_max": int(cfg.computation.t_max),
            "ood_t_max": int(cfg.computation.ood_t_max),
            "replay_ratio": float(args.replay_ratio),
            "evolution_enabled": False,
        },
        "suite_wall_sec": suite_wall_sec,
        "peak_rss_mb": peak_rss_mb,
        "summary": summary,
        "runs": all_runs,
    }
    _assert_finite(payload)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_csv = Path(args.output_csv)
    _write_csv(all_rows, out_csv)

    print(
        f"\n[V2.0.5] Done in {suite_wall_sec:.1f}s | peak RSS={peak_rss_mb:.2f} MB | "
        f"wrote {out_json} and {out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    main()
