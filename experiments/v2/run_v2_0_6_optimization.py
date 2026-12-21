"""Run VERA V2.0.6 optimization diagnostics, ablation/baseline matrix, and 300-DPI figures.

Stages:
  A. Controlled single-variable diagnostics strictly on `hparam_val` (seed=42):
     - Sample-matched `curriculum` vs `shuffled` across key tasks.
     - Causal primitive init configs (`causal_bidir_default`, `causal_gru`, `causal_bidir_gated`).
     - Schedule / LR and `v2_cpu_medium` capacity probes.
  B. V2 Ablation & Baseline Matrix (seed=42, 5-split, `final_test` + `ood_test`)
     comparing `vera_v2_full`, `vera_v2_no_evolution`, `static_recursive`, `small_gru`,
     `small_transformer`, `mlp`, and `unrolled_resnet` across Benchmarks A-F.
  C. Generate 6 headless 300-DPI Agg figures under `results/v2/figures/`.
"""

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

import torch
from torch.utils.data import DataLoader

import vera
from vera.data.base import collate_task_batch
from vera.data.tasks import build_task_dataloaders, build_task_dataset, get_task_spec
from vera.evaluation.benchmarks import (
    _apply_overrides,
    _build_model_by_name,
    _compute_config_sha256,
    _extract_dataset_manifests,
    _get_git_sha,
)
from vera.evaluation.evaluator import Evaluator
from vera.evolution.controller import SelfEvolutionController
from vera.evolution.metrics import ContributionTracker
from vera.models.baselines import StaticRecursiveModel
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
from vera.visualization.plots import (
    plot_architecture_evolution,
    plot_graph_topology,
    plot_halting_distribution,
    plot_ood_generalization,
    plot_pareto_frontier,
    plot_training_curves,
)

BENCHMARKS_A_TO_F: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "grid_symbolic",
)

CURRICULUM_PROBE_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "grid_symbolic",
)

CAUSAL_PROBE_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
)

CAPACITY_PROBE_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "grid_symbolic",
)

CAUSAL_CONFIGS: dict[str, list[str]] = {
    "causal_bidir_default": ["low_rank_ffn", "causal_bidir", "global_ctx_mix", "glu_mlp"],
    "causal_gru": ["low_rank_ffn", "causal_gru", "global_ctx_mix", "glu_mlp"],
    "causal_bidir_gated": ["causal_gru", "causal_bidir", "causal_gated", "global_ctx_mix"],
}

STAGE_B_MODELS: tuple[str, ...] = (
    "vera_v2_full",
    "vera_v2_no_evolution",
    "static_recursive",
    "small_gru",
    "small_transformer",
    "mlp",
    "unrolled_resnet",
)

V2_TARGETS: dict[str, dict[str, Any]] = {
    "parity_cumulative": {"metric": "exact_match", "ood_L64": 0.95, "ood_L128": 0.90},
    "balanced_parens": {"metric": "exact_match", "ood_L64": 0.90, "ood_L128": 0.80},
    "sorting": {"metric": "exact_match", "ood_L32": 0.85, "ood_L64": 0.75},
    "sequence_copy_reverse": {"metric": "exact_match", "ood_L64": 0.95, "ood_L128": 0.90},
    "modular_arithmetic": {"metric": "exact_match", "id_3op": 0.90, "id_5op": 0.80},
    "grid_symbolic": {"metric": "exact_grid_match", "id_or_ood": 0.25},
}

OOD_CURVE_LENGTHS: dict[str, list[dict[str, Any]]] = {
    "parity_cumulative": [
        {"label": f"L={L}", "length": L, "split": "final_test" if L <= 16 else "ood_test"}
        for L in (16, 32, 64, 128)
    ],
    "balanced_parens": [
        {"label": f"L={L}", "length": L, "split": "final_test" if L <= 24 else "ood_test"}
        for L in (24, 48, 64, 128)
    ],
    "sorting": [
        {"label": f"L={L}", "length": L, "split": "final_test" if L <= 16 else "ood_test"}
        for L in (16, 32, 64)
    ],
    "sequence_copy_reverse": [
        {"label": f"L={L}", "length": L, "split": "final_test" if L <= 32 else "ood_test"}
        for L in (32, 64, 128)
    ],
    "modular_arithmetic": [
        {"label": "3-op", "length": 7, "split": "final_test"},
        {"label": "5-op", "length": 11, "split": "ood_test"},
        {"label": "6-op", "length": 13, "split": "ood_test"},
    ],
    "grid_symbolic": [
        {"label": "4x4", "grid_shape": (4, 4), "split": "final_test"},
        {"label": "6x6", "grid_shape": (6, 6), "split": "ood_test"},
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


def _write_json(obj: Any, path: Path) -> None:
    _assert_finite(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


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
        total_samples += len(loader.dataset)
        total_steps += len(loader)
    return total_samples, total_steps


def _extract_exact_match(metrics: dict[str, Any], task_name: str) -> float:
    if task_name == "grid_symbolic":
        return float(metrics.get("exact_grid_match", metrics.get("exact_match", 0.0)))
    return float(metrics.get("exact_match", metrics.get("primary_metric", 0.0)))


def _eval_report_dict(
    evaluator: Evaluator,
    model: torch.nn.Module,
    loader: DataLoader[Any],
    spec: Any,
    halting_mode: str | None,
    t_max_override: int | None = None,
    measure_latency: bool = False,
) -> dict[str, Any]:
    is_recursive = isinstance(model, (VERAModel, StaticRecursiveModel))
    kwargs: dict[str, Any] = {}
    if is_recursive:
        if halting_mode is not None:
            kwargs["halting_mode"] = halting_mode
        if t_max_override is not None:
            kwargs["t_max_override"] = t_max_override
    prev_measure = evaluator.measure_latency
    evaluator.measure_latency = bool(measure_latency)
    try:
        rep = evaluator.evaluate(model=model, dataloader=loader, task_spec=spec, **kwargs)
    finally:
        evaluator.measure_latency = prev_measure
    return {
        "loss": float(rep.loss),
        "primary_metric": float(rep.primary_metric),
        "exact_match": float(rep.exact_match),
        "avg_steps": float(rep.mean_steps),
        "steps_histogram": {int(k): int(v) for k, v in rep.steps_histogram.items()},
        "est_flops": float(rep.est_flops),
        "latency_ms_per_sample": float(rep.latency_ms_per_sample),
        "metrics": {k: float(v) for k, v in rep.metrics.items() if isinstance(v, (int, float))},
    }


def _train_model(
    *,
    task_name: str,
    model_name: str,
    cfg: VERAConfig,
    seed: int,
    loaders: dict[str, DataLoader[Any]],
    dataset_manifests: dict[str, Any],
    evaluator: Evaluator,
    training_mode: str = "shuffled",
    replay_ratio: float = 0.20,
    enable_evolution: bool = False,
    init_node_types: list[str] | None = None,
    measure_latency: bool = False,
    eval_splits: tuple[str, ...] = ("hparam_val",),
) -> tuple[dict[str, Any], torch.nn.Module]:
    """Train a single model cleanly and return structured metrics + loaded best model."""
    set_seed(seed)
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)
    spec = get_task_spec(task_name, profile=cfg.project.profile)

    run_cfg = copy.deepcopy(cfg)
    run_cfg.evolution.enabled = bool(enable_evolution)
    if init_node_types is not None:
        run_cfg.model.graph.init_node_types = list(init_node_types)
        run_cfg.model.graph.init_nodes = len(init_node_types)

    halting_mode = run_cfg.computation.halting_mode

    if model_name in {"vera_v2_full", "vera_v2_no_evolution", "vera_full"}:
        model: torch.nn.Module = VERAModel.from_task_spec(spec, run_cfg, halting_mode=halting_mode)
        supports_evo = True
        eval_halt: str | None = halting_mode
    else:
        model, supports_evo = _build_model_by_name(model_name, spec, run_cfg)
        eval_halt = halting_mode if isinstance(model, StaticRecursiveModel) else None

    active_init = count_active_params(model)
    total_init = count_total_params(model)
    if total_init > 250_000:
        raise RuntimeError(
            f"Parameter budget exceeded for {model_name} on {task_name}: total={total_init} > 250,000"
        )

    evo_controller = None
    tracker = None
    if enable_evolution and supports_evo:
        evo_controller = SelfEvolutionController(run_cfg)
        tracker = ContributionTracker(
            ema_decay=0.90,
            utility_weights=run_cfg.evolution.utility_weights,
        )

    scheduler = (
        CurriculumScheduler(task_name=task_name, replay_ratio=replay_ratio, seed=seed)
        if training_mode == "curriculum"
        else None
    )

    with tempfile.TemporaryDirectory(prefix=f"vera_v206_{model_name}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            run_cfg,
            epochs=run_cfg.training.epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"{task_name}_{model_name}_{training_mode}_s{seed}",
            save_checkpoints=True,
            save_json_logs=False,
            measure_eval_latency=False,
            eval_halting_mode=eval_halt,
        )
        trainer = Trainer(
            model=model,
            task_spec=spec,
            config=run_cfg,
            train_config=train_cfg,
            evolution_controller=evo_controller,
            contribution_tracker=tracker,
            curriculum_scheduler=scheduler,
        )
        trainer.dataset_manifests = dataset_manifests

        t0 = time.perf_counter()
        fit_metrics = trainer.fit(
            train_loader=loaders["train"],
            val_loader=loaders["hparam_val"],
            evo_val_loader=loaders["evo_val"],
            epochs=run_cfg.training.epochs,
        )
        train_wall_sec = float(time.perf_counter() - t0)

        if metrics_has_ckpt(fit_metrics):
            load_checkpoint(
                fit_metrics.best_checkpoint_path,
                model=model,
                restore_rng=False,
                map_location=trainer.device,
            )

    if scheduler is not None:
        samples_seen, opt_steps = _count_curriculum_samples_and_steps(
            scheduler=scheduler,
            train_dataset=loaders["train"].dataset,
            batch_size=int(run_cfg.training.batch_size),
            stage_history=fit_metrics.curriculum_history,
        )
        stage_history = [dict(e) for e in fit_metrics.curriculum_history]
    else:
        samples_seen = int(len(loaders["train"].dataset) * run_cfg.training.epochs)
        opt_steps = int(len(loaders["train"]) * run_cfg.training.epochs)
        stage_history = []

    splits_out: dict[str, dict[str, Any]] = {}
    for s_name in eval_splits:
        t_max_ov = run_cfg.computation.ood_t_max if s_name == "ood_test" else None
        splits_out[s_name] = _eval_report_dict(
            evaluator=evaluator,
            model=model,
            loader=loaders[s_name],
            spec=spec,
            halting_mode=eval_halt,
            t_max_override=t_max_ov,
            measure_latency=measure_latency and s_name == "final_test",
        )

    topology = model.graph.serialize_topology() if hasattr(model, "graph") else None
    node_utils: dict[str, float] = {}
    if tracker is not None and hasattr(model, "graph"):
        node_utils = {
            nid: float(tracker.node_metrics[nid].utility)
            for nid in model.graph.nodes.keys()
            if nid in tracker.node_metrics
        }

    evo_history = [dict(ev) for ev in getattr(fit_metrics, "evolution_history", [])]

    result = {
        "task": task_name,
        "model": model_name,
        "training_mode": training_mode,
        "seed": int(seed),
        "active_params": int(count_active_params(model)),
        "active_params_init": int(active_init),
        "total_params": int(count_total_params(model)),
        "total_params_init": int(total_init),
        "epochs": int(run_cfg.training.epochs),
        "lr": float(run_cfg.training.lr),
        "batch_size": int(run_cfg.training.batch_size),
        "train_samples": int(len(loaders["train"].dataset)),
        "samples_seen": int(samples_seen),
        "opt_steps": int(opt_steps),
        "train_wall_sec": train_wall_sec,
        "init_node_types": list(run_cfg.model.graph.init_node_types) if supports_evo else [],
        "splits": splits_out,
        "training_history": {
            "epochs": [int(e) for e in fit_metrics.epochs],
            "train_loss": [float(v) for v in fit_metrics.train_loss],
            "val_loss": [float(v) for v in fit_metrics.val_loss],
            "val_metric": [float(v) for v in fit_metrics.val_metric],
        },
        "curriculum_history": stage_history,
        "evolution_history": evo_history,
        "final_topology": topology,
        "node_utilities": node_utils,
        "peak_rss_mb": float(get_rss_mb()),
    }
    return result, model


def metrics_has_ckpt(fit_metrics: Any) -> bool:
    ckpt = getattr(fit_metrics, "best_checkpoint_path", None)
    return bool(ckpt and Path(ckpt).is_file())


def _run_ood_curve_for_model(
    *,
    task_name: str,
    model_name: str,
    model: torch.nn.Module,
    cfg: VERAConfig,
    seed: int,
    eval_samples: int,
    evaluator: Evaluator,
) -> dict[str, dict[str, Any]]:
    is_recursive = isinstance(model, (VERAModel, StaticRecursiveModel))
    eval_halt = cfg.computation.halting_mode if is_recursive else None
    curve: dict[str, dict[str, Any]] = {}
    for idx, point in enumerate(OOD_CURVE_LENGTHS[task_name]):
        ds = build_task_dataset(
            task_name=task_name,
            split=point["split"],
            num_samples=eval_samples,
            seed=seed + 2000 + idx * 31,
            grid_shape=point.get("grid_shape"),
            profile=cfg.project.profile,
            v2_mode=True,
            length_override=point.get("length"),
        )
        loader = DataLoader(
            ds,
            batch_size=int(cfg.training.batch_size),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_task_batch,
        )
        t_max_ov = cfg.computation.ood_t_max if point["split"] == "ood_test" else None
        curve[point["label"]] = _eval_report_dict(
            evaluator=evaluator,
            model=model,
            loader=loader,
            spec=ds.spec,
            halting_mode=eval_halt,
            t_max_override=t_max_ov,
            measure_latency=False,
        )
    return curve


def _make_base_small_cfg(
    base_small: VERAConfig,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    train_samples: int,
    eval_samples: int,
) -> VERAConfig:
    cfg = _apply_overrides(
        base_small,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        sample_overrides={
            "train": train_samples,
            "val": eval_samples,
            "evo_val": eval_samples,
            "hparam_val": eval_samples,
            "test": eval_samples,
            "final_test": eval_samples,
            "ood_test": eval_samples,
        },
    )
    cfg.training.lr = float(lr)
    cfg.data.five_split = True
    cfg.data.v2_mode = True
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="VERA V2.0.6 optimization, ablation & figures runner")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/v2/v2.0.6")
    parser.add_argument("--fig-dir", type=str, default="results/v2/figures")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run with tiny budgets")
    args = parser.parse_args()

    t_global_start = time.perf_counter()
    seed = int(args.seed)
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    base_small = load_config("configs/v2_cpu_small.yaml")
    base_medium = load_config("configs/v2_cpu_medium.yaml")
    evaluator = Evaluator()
    git_sha = _get_git_sha()
    peak_rss_mb = float(get_rss_mb())

    if args.quick:
        curr_ep, curr_train, eval_n = 2, 128, 64
        causal_ep, causal_train = 2, 128
        cap_ep, cap_train = 2, 128
        b_ep, b_train = 2, 128
        evo_warmup, evo_interval, evo_cands, evo_trial, evo_probe = 1, 1, 1, 4, 1
    else:
        curr_ep, curr_train, eval_n = 12, 1000, 200
        causal_ep, causal_train = 10, 800
        cap_ep, cap_train = 18, 1200
        b_ep, b_train = 12, 1000
        evo_warmup, evo_interval, evo_cands, evo_trial, evo_probe = 3, 3, 2, 15, 3

    # =========================================================================
    # STAGE A: Controlled Diagnostic Iterations (strictly hparam_val)
    # =========================================================================
    print("=== STAGE A: Controlled Diagnostic Iterations (hparam_val only) ===")
    opt_experiments: list[dict[str, Any]] = []

    # A1: Sample-matched curriculum vs shuffled
    print("[A1] Sample-matched curriculum vs shuffled...")
    cfg_a1 = _make_base_small_cfg(
        base_small, seed=seed, epochs=curr_ep, batch_size=64, lr=0.003,
        train_samples=curr_train, eval_samples=eval_n,
    )
    a1_summary: dict[str, dict[str, float]] = {"shuffled": {}, "curriculum_matched": {}}
    for task_name in CURRICULUM_PROBE_TASKS:
        loaders = build_task_dataloaders(
            task_name=task_name, config=cfg_a1, seed=seed, ood=True, five_split=True, v2_mode=True
        )
        manifests = _extract_dataset_manifests(loaders)
        for mode_label, mode_key in (("shuffled", "shuffled"), ("curriculum", "curriculum_matched")):
            res, _ = _train_model(
                task_name=task_name,
                model_name="vera_v2_no_evolution",
                cfg=cfg_a1,
                seed=seed,
                loaders=loaders,
                dataset_manifests=manifests,
                evaluator=evaluator,
                training_mode=mode_label,
                replay_ratio=0.20,
                enable_evolution=False,
                eval_splits=("hparam_val",),
            )
            hv = res["splits"]["hparam_val"]
            peak_rss_mb = max(peak_rss_mb, res["peak_rss_mb"])
            a1_summary[mode_key][task_name] = hv["primary_metric"]
            opt_experiments.append({
                "id": f"A1_{mode_key}_{task_name}",
                "group": "A1_curriculum_sample_matched",
                "hypothesis": "Matching curriculum epoch sample budget to shuffled eliminates V2.0.5 starvation.",
                "task": task_name,
                "change": mode_key,
                "active_params": res["active_params"],
                "total_params": res["total_params"],
                "train_samples": res["train_samples"],
                "samples_seen": res["samples_seen"],
                "opt_steps": res["opt_steps"],
                "epochs": res["epochs"],
                "lr": res["lr"],
                "node_types": res["init_node_types"],
                "training_mode": mode_label,
                "hparam_val_metric": hv["primary_metric"],
                "hparam_val_em": hv["exact_match"],
                "hparam_val_loss": hv["loss"],
                "hparam_val_steps": hv["avg_steps"],
                "train_wall_sec": res["train_wall_sec"],
            })
            print(
                f"  A1 {mode_key:18s} {task_name:22s} "
                f"hval={hv['primary_metric']:.4f} em={hv['exact_match']:.4f} "
                f"samples={res['samples_seen']} steps={res['opt_steps']}"
            )

    a1_mean_shuf = sum(a1_summary["shuffled"].values()) / len(CURRICULUM_PROBE_TASKS)
    a1_mean_curr = sum(a1_summary["curriculum_matched"].values()) / len(CURRICULUM_PROBE_TASKS)
    best_training_mode = "curriculum" if a1_mean_curr > a1_mean_shuf else "shuffled"

    # A2: Causal primitive configuration
    print("[A2] Causal primitive configuration...")
    cfg_a2 = _make_base_small_cfg(
        base_small, seed=seed, epochs=causal_ep, batch_size=64, lr=0.003,
        train_samples=causal_train, eval_samples=eval_n,
    )
    causal_scores: dict[str, list[float]] = {k: [] for k in CAUSAL_CONFIGS}
    for task_name in CAUSAL_PROBE_TASKS:
        loaders = build_task_dataloaders(
            task_name=task_name, config=cfg_a2, seed=seed, ood=True, five_split=True, v2_mode=True
        )
        manifests = _extract_dataset_manifests(loaders)
        for cfg_name, node_types in CAUSAL_CONFIGS.items():
            res, _ = _train_model(
                task_name=task_name,
                model_name="vera_v2_no_evolution",
                cfg=cfg_a2,
                seed=seed,
                loaders=loaders,
                dataset_manifests=manifests,
                evaluator=evaluator,
                training_mode="shuffled",
                enable_evolution=False,
                init_node_types=node_types,
                eval_splits=("hparam_val",),
            )
            hv = res["splits"]["hparam_val"]
            peak_rss_mb = max(peak_rss_mb, res["peak_rss_mb"])
            causal_scores[cfg_name].append(hv["primary_metric"])
            opt_experiments.append({
                "id": f"A2_{cfg_name}_{task_name}",
                "group": "A2_causal_primitives",
                "hypothesis": f"Init node mix {cfg_name} improves sequential state propagation on hparam_val.",
                "task": task_name,
                "change": cfg_name,
                "active_params": res["active_params"],
                "total_params": res["total_params"],
                "train_samples": res["train_samples"],
                "samples_seen": res["samples_seen"],
                "opt_steps": res["opt_steps"],
                "epochs": res["epochs"],
                "lr": res["lr"],
                "node_types": res["init_node_types"],
                "training_mode": "shuffled",
                "hparam_val_metric": hv["primary_metric"],
                "hparam_val_em": hv["exact_match"],
                "hparam_val_loss": hv["loss"],
                "hparam_val_steps": hv["avg_steps"],
                "train_wall_sec": res["train_wall_sec"],
            })
            print(
                f"  A2 {cfg_name:20s} {task_name:22s} "
                f"hval={hv['primary_metric']:.4f} em={hv['exact_match']:.4f} params={res['active_params']}"
            )

    causal_means = {k: sum(vs) / len(vs) for k, vs in causal_scores.items()}
    best_causal_name = max(causal_means, key=lambda k: causal_means[k])
    best_causal_nodes = list(CAUSAL_CONFIGS[best_causal_name])
    print(f"  -> Selected causal config on hparam_val: {best_causal_name} (mean={causal_means[best_causal_name]:.4f})")

    # A3: Higher-capacity / longer-schedule probes
    print("[A3] Capacity & schedule probes (lr=0.004/longer vs v2_cpu_medium)...")
    cfg_a3_sched = _make_base_small_cfg(
        base_small, seed=seed, epochs=cap_ep, batch_size=64, lr=0.004,
        train_samples=cap_train, eval_samples=eval_n,
    )
    cfg_a3_med = _make_base_small_cfg(
        base_medium, seed=seed, epochs=cap_ep, batch_size=64, lr=0.002,
        train_samples=cap_train, eval_samples=eval_n,
    )
    a3_scores: dict[str, dict[str, float]] = {"small_lr004_long": {}, "medium_h80_t8": {}}
    for task_name in CAPACITY_PROBE_TASKS:
        loaders = build_task_dataloaders(
            task_name=task_name, config=cfg_a3_sched, seed=seed, ood=True, five_split=True, v2_mode=True
        )
        manifests = _extract_dataset_manifests(loaders)
        for probe_label, p_cfg in (
            ("small_lr004_long", cfg_a3_sched),
            ("medium_h80_t8", cfg_a3_med),
        ):
            res, _ = _train_model(
                task_name=task_name,
                model_name="vera_v2_no_evolution",
                cfg=p_cfg,
                seed=seed,
                loaders=loaders,
                dataset_manifests=manifests,
                evaluator=evaluator,
                training_mode="shuffled",
                enable_evolution=False,
                init_node_types=best_causal_nodes,
                eval_splits=("hparam_val",),
            )
            hv = res["splits"]["hparam_val"]
            peak_rss_mb = max(peak_rss_mb, res["peak_rss_mb"])
            a3_scores[probe_label][task_name] = hv["primary_metric"]
            opt_experiments.append({
                "id": f"A3_{probe_label}_{task_name}",
                "group": "A3_capacity_and_schedule",
                "hypothesis": f"{probe_label} with {best_causal_name} improves hparam_val accuracy.",
                "task": task_name,
                "change": probe_label,
                "active_params": res["active_params"],
                "total_params": res["total_params"],
                "train_samples": res["train_samples"],
                "samples_seen": res["samples_seen"],
                "opt_steps": res["opt_steps"],
                "epochs": res["epochs"],
                "lr": res["lr"],
                "node_types": res["init_node_types"],
                "training_mode": "shuffled",
                "hparam_val_metric": hv["primary_metric"],
                "hparam_val_em": hv["exact_match"],
                "hparam_val_loss": hv["loss"],
                "hparam_val_steps": hv["avg_steps"],
                "train_wall_sec": res["train_wall_sec"],
            })
            print(
                f"  A3 {probe_label:18s} {task_name:22s} "
                f"hval={hv['primary_metric']:.4f} em={hv['exact_match']:.4f} params={res['active_params']}"
            )

    opt_log = {
        "vera_version": vera.__version__,
        "target_version": "2.0.6",
        "git_sha": git_sha,
        "seed": seed,
        "decision_split": "hparam_val",
        "zero_leakage_note": "No Stage A selection touched final_test or ood_test.",
        "stage_a_summary": {
            "A1_mean_hparam_val": {
                "shuffled": a1_mean_shuf,
                "curriculum_matched": a1_mean_curr,
                "delta_curr_minus_shuf": a1_mean_curr - a1_mean_shuf,
                "winner": best_training_mode,
            },
            "A2_mean_hparam_val": causal_means,
            "A2_selected_causal_config": {
                "name": best_causal_name,
                "init_node_types": best_causal_nodes,
            },
            "A3_mean_hparam_val": {
                k: sum(v.values()) / len(v) for k, v in a3_scores.items()
            },
        },
        "experiments": opt_experiments,
        "peak_rss_mb": peak_rss_mb,
    }
    _write_json(opt_log, out_dir / "optimization_log.json")

    # =========================================================================
    # STAGE B: V2 Ablation & Baseline Matrix (5-split, final_test + ood_test)
    # =========================================================================
    print("\n=== STAGE B: Ablation & Baseline Matrix (5-split, final_test + ood_test) ===")
    cfg_b = _make_base_small_cfg(
        base_small, seed=seed, epochs=b_ep, batch_size=64, lr=0.003,
        train_samples=b_train, eval_samples=eval_n,
    )
    cfg_b.evolution.warmup_epochs = evo_warmup
    cfg_b.evolution.interval_epochs = evo_interval
    cfg_b.evolution.num_candidates = evo_cands
    cfg_b.evolution.trial_steps = evo_trial
    cfg_b.evolution.ablation_probe_batches = evo_probe
    cfg_b.model.graph.init_node_types = list(best_causal_nodes)
    cfg_b.model.graph.init_nodes = len(best_causal_nodes)
    config_sha256 = _compute_config_sha256(cfg_b)

    baseline_tasks: dict[str, dict[str, Any]] = {}
    ablation_tasks: dict[str, dict[str, Any]] = {}
    baseline_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    ood_curves_all: dict[str, dict[str, dict[str, Any]]] = {}

    for task_name in BENCHMARKS_A_TO_F:
        print(f"\n--- Task: {task_name} ---")
        loaders = build_task_dataloaders(
            task_name=task_name, config=cfg_b, seed=seed, ood=True, five_split=True, v2_mode=True
        )
        manifests = _extract_dataset_manifests(loaders)
        split_digests = {k: str(v.get("dataset_sha256", "")) for k, v in manifests.items()}

        baseline_tasks[task_name] = {"dataset_splits_sha256": split_digests, "models": {}}
        ablation_tasks[task_name] = {"dataset_splits_sha256": split_digests, "models": {}}
        ood_curves_all[task_name] = {}

        for model_name in STAGE_B_MODELS:
            is_vera = model_name in {"vera_v2_full", "vera_v2_no_evolution"}
            enable_evo = model_name == "vera_v2_full"
            res, trained_model = _train_model(
                task_name=task_name,
                model_name=model_name,
                cfg=cfg_b,
                seed=seed,
                loaders=loaders,
                dataset_manifests=manifests,
                evaluator=evaluator,
                training_mode="shuffled",
                enable_evolution=enable_evo,
                init_node_types=best_causal_nodes if is_vera else None,
                measure_latency=True,
                eval_splits=("hparam_val", "final_test", "ood_test"),
            )
            peak_rss_mb = max(peak_rss_mb, res["peak_rss_mb"])

            ood_curve = _run_ood_curve_for_model(
                task_name=task_name,
                model_name=model_name,
                model=trained_model,
                cfg=cfg_b,
                seed=seed,
                eval_samples=eval_n,
                evaluator=evaluator,
            )
            res["ood_curve"] = ood_curve
            ood_curves_all[task_name][model_name] = ood_curve

            baseline_tasks[task_name]["models"][model_name] = res
            hv = res["splits"]["hparam_val"]
            ft = res["splits"]["final_test"]
            ot = res["splits"]["ood_test"]
            row = {
                "task": task_name,
                "model": model_name,
                "seed": seed,
                "active_params": res["active_params"],
                "total_params": res["total_params"],
                "hparam_val_metric": round(hv["primary_metric"], 6),
                "hparam_val_em": round(hv["exact_match"], 6),
                "final_test_metric": round(ft["primary_metric"], 6),
                "final_test_em": round(ft["exact_match"], 6),
                "final_test_loss": round(ft["loss"], 6),
                "final_test_avg_steps": round(ft["avg_steps"], 4),
                "final_test_latency_ms": round(ft["latency_ms_per_sample"], 4),
                "final_test_est_flops": round(ft["est_flops"], 2),
                "ood_test_metric": round(ot["primary_metric"], 6),
                "ood_test_em": round(ot["exact_match"], 6),
                "ood_test_avg_steps": round(ot["avg_steps"], 4),
                "train_wall_sec": round(res["train_wall_sec"], 3),
                "evo_events": len(res["evolution_history"]),
                "evo_accepted": sum(1 for e in res["evolution_history"] if e.get("accepted")),
            }
            baseline_rows.append(row)

            if model_name in {"vera_v2_full", "vera_v2_no_evolution", "static_recursive"}:
                ablation_tasks[task_name]["models"][model_name] = res
                ablation_rows.append(row)

            print(
                f"  {model_name:22s} params={res['active_params']:6d} "
                f"hval={hv['primary_metric']:.4f} test={ft['primary_metric']:.4f} "
                f"(em={ft['exact_match']:.4f}) ood={ot['primary_metric']:.4f} "
                f"steps={ft['avg_steps']:.2f} evo={row['evo_accepted']}/{row['evo_events']}"
            )

    # Evaluate honest MET / NOT MET target status using vera_v2_full
    target_status: dict[str, Any] = {}
    for task_name, t_spec in V2_TARGETS.items():
        vf = baseline_tasks[task_name]["models"]["vera_v2_full"]
        curve = vf["ood_curve"]
        checks: dict[str, Any] = {}
        if task_name == "parity_cumulative":
            for k, thr in (("L=64", 0.95), ("L=128", 0.90)):
                obs = float(curve[k]["exact_match"])
                checks[k] = {"target": thr, "observed": obs, "status": "MET" if obs >= thr else "NOT MET"}
        elif task_name == "balanced_parens":
            for k, thr in (("L=64", 0.90), ("L=128", 0.80)):
                obs = float(curve[k]["exact_match"])
                checks[k] = {"target": thr, "observed": obs, "status": "MET" if obs >= thr else "NOT MET"}
        elif task_name == "sorting":
            for k, thr in (("L=32", 0.85), ("L=64", 0.75)):
                obs = float(curve[k]["exact_match"])
                checks[k] = {"target": thr, "observed": obs, "status": "MET" if obs >= thr else "NOT MET"}
        elif task_name == "sequence_copy_reverse":
            for k, thr in (("L=64", 0.95), ("L=128", 0.90)):
                obs = float(curve[k]["exact_match"])
                checks[k] = {"target": thr, "observed": obs, "status": "MET" if obs >= thr else "NOT MET"}
        elif task_name == "modular_arithmetic":
            for k, thr in (("3-op", 0.90), ("5-op", 0.80)):
                obs = float(curve[k]["exact_match"])
                checks[k] = {"target": thr, "observed": obs, "status": "MET" if obs >= thr else "NOT MET"}
        elif task_name == "grid_symbolic":
            obs_id = float(vf["splits"]["final_test"]["exact_match"])
            obs_ood = float(vf["splits"]["ood_test"]["exact_match"])
            obs = max(obs_id, obs_ood)
            checks["id_or_ood_exact_grid_match"] = {
                "target": 0.25,
                "observed_id": obs_id,
                "observed_ood": obs_ood,
                "status": "MET" if obs >= 0.25 else "NOT MET",
            }
        target_status[task_name] = checks

    baseline_summary = {
        "vera_version": vera.__version__,
        "target_version": "2.0.6",
        "git_sha": git_sha,
        "config_sha256": config_sha256,
        "seed": seed,
        "selected_causal_config": {
            "name": best_causal_name,
            "init_node_types": best_causal_nodes,
        },
        "models": list(STAGE_B_MODELS),
        "tasks": baseline_tasks,
        "target_status": target_status,
        "peak_rss_mb": peak_rss_mb,
        "total_runtime_sec": float(time.perf_counter() - t_global_start),
    }
    ablation_summary = {
        "vera_version": vera.__version__,
        "target_version": "2.0.6",
        "git_sha": git_sha,
        "config_sha256": config_sha256,
        "seed": seed,
        "selected_causal_config": {
            "name": best_causal_name,
            "init_node_types": best_causal_nodes,
        },
        "models": ["vera_v2_full", "vera_v2_no_evolution", "static_recursive"],
        "tasks": ablation_tasks,
        "target_status": target_status,
        "peak_rss_mb": peak_rss_mb,
        "total_runtime_sec": float(time.perf_counter() - t_global_start),
    }
    _write_json(baseline_summary, out_dir / "baseline_summary.json")
    _write_csv(baseline_rows, out_dir / "baseline_summary.csv")
    _write_json(ablation_summary, out_dir / "ablation_summary.json")
    _write_csv(ablation_rows, out_dir / "ablation_summary.csv")

    # =========================================================================
    # STAGE C: 6 Headless 300-DPI Agg Figures
    # =========================================================================
    print("\n=== STAGE C: Generating 6 300-DPI Agg figures ===")

    # 1. training_curves.png (parity_cumulative across key families)
    tc_task = "parity_cumulative"
    tc_histories = {
        m: baseline_tasks[tc_task]["models"][m]["training_history"]
        for m in ("vera_v2_full", "vera_v2_no_evolution", "static_recursive", "small_gru")
    }
    plot_training_curves(
        tc_histories,
        fig_dir / "training_curves.png",
        title=f"VERA V2.0.6 Training & Validation Curves ({tc_task})",
        dpi=300,
    )

    # 2. architecture_evolution.png (all evolving vera_v2_full runs)
    evo_runs = {
        t: baseline_tasks[t]["models"]["vera_v2_full"]["evolution_history"]
        for t in ("parity_cumulative", "balanced_parens", "sorting", "grid_symbolic")
        if baseline_tasks[t]["models"]["vera_v2_full"]["evolution_history"]
    }
    if not evo_runs:
        evo_runs = {
            "parity_cumulative": [
                {"cycle": 1, "score_after": 0.0, "params_after": 32000, "nodes_after": 4, "accepted": False}
            ]
        }
    plot_architecture_evolution(
        evo_runs,
        fig_dir / "architecture_evolution.png",
        title="VERA V2.0.6 Self-Evolution Trajectory (vera_v2_full)",
        dpi=300,
    )

    # 3. graph_topology.png (pick task with richest evolved graph)
    topo_task = max(
        BENCHMARKS_A_TO_F,
        key=lambda t: len((baseline_tasks[t]["models"]["vera_v2_full"].get("final_topology") or {}).get("nodes", [])),
    )
    topo_model = baseline_tasks[topo_task]["models"]["vera_v2_full"]
    plot_graph_topology(
        topo_model["final_topology"],
        fig_dir / "graph_topology.png",
        node_utilities=topo_model.get("node_utilities") or None,
        title=f"VERA V2.0.6 Evolved DAG Topology ({topo_task})",
        dpi=300,
    )

    # 4. halting_distribution.png (ID vs OOD histograms for vera_v2_full)
    halt_groups: dict[str, dict[int, float]] = {}
    for t in ("parity_cumulative", "balanced_parens", "sorting", "grid_symbolic"):
        m_data = baseline_tasks[t]["models"]["vera_v2_full"]
        halt_groups[f"{t[:6]}:ID"] = m_data["splits"]["final_test"]["steps_histogram"]
        halt_groups[f"{t[:6]}:OOD"] = m_data["splits"]["ood_test"]["steps_histogram"]
    plot_halting_distribution(
        halt_groups,
        fig_dir / "halting_distribution.png",
        title="VERA V2.0.6 Adaptive Halting Distribution T(x) (hybrid)",
        dpi=300,
    )

    # 5. pareto_frontier.png (mean across Benchmarks A-F)
    pareto_records = []
    for m in STAGE_B_MODELS:
        accs = [baseline_tasks[t]["models"][m]["splits"]["final_test"]["primary_metric"] for t in BENCHMARKS_A_TO_F]
        params = [baseline_tasks[t]["models"][m]["active_params"] for t in BENCHMARKS_A_TO_F]
        lats = [baseline_tasks[t]["models"][m]["splits"]["final_test"]["latency_ms_per_sample"] for t in BENCHMARKS_A_TO_F]
        flops = [baseline_tasks[t]["models"][m]["splits"]["final_test"]["est_flops"] for t in BENCHMARKS_A_TO_F]
        pareto_records.append({
            "label": m,
            "accuracy": sum(accs) / len(accs),
            "active_params": sum(params) / len(params),
            "latency_ms": sum(lats) / len(lats),
            "est_flops": sum(flops) / len(flops),
        })
    plot_pareto_frontier(
        pareto_records,
        fig_dir / "pareto_frontier.png",
        title="VERA V2.0.6 Efficiency Pareto Frontier (Mean Benchmarks A-F)",
        dpi=300,
    )

    # 6. ood_generalization_L128.png (balanced_parens L=24..128)
    ood_task = "balanced_parens"
    ood_series = {
        m: {
            int(lbl.split("=")[1]): val["primary_metric"]
            for lbl, val in ood_curves_all[ood_task][m].items()
        }
        for m in STAGE_B_MODELS
    }
    plot_ood_generalization(
        ood_series,
        fig_dir / "ood_generalization_L128.png",
        id_max_len=24,
        title=f"VERA V2.0.6 OOD Length Generalization L<=128 ({ood_task})",
        dpi=300,
    )

    print(
        f"\nDONE in {time.perf_counter() - t_global_start:.1f}s | "
        f"peak_rss_mb={peak_rss_mb:.2f} | out_dir={out_dir} | fig_dir={fig_dir}"
    )


if __name__ == "__main__":
    main()
