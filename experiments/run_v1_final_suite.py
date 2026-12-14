"""Run VERA v1.0.0 Final Multi-Seed Benchmark, Ablation, OOD Sweep, and Figure Suite."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

import vera
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation.benchmarks import (
    DEFAULT_ABLATIONS,
    DEFAULT_BENCHMARK_MODELS,
    AblationRunner,
    BenchmarkRunner,
    OODLengthSweep,
    _build_model_by_name,
)
from vera.evaluation.evaluator import Evaluator
from vera.evolution.controller import SelfEvolutionController
from vera.evolution.metrics import ContributionTracker
from vera.models.vera_model import VERAModel
from vera.training.losses import TaskLossAdapter
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import load_config
from vera.utils.profiling import configure_cpu_threads
from vera.utils.seed import set_seed
from vera.visualization.plots import (
    plot_architecture_evolution,
    plot_graph_topology,
    plot_halting_distribution,
    plot_ood_generalization,
    plot_pareto_frontier,
    plot_training_curves,
)

BENCHMARK_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "sorting",
    "balanced_parens",
    "grid_symbolic",
)

ABLATION_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "grid_symbolic",
)

OOD_SWEEP_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "ood_length_gen",
)

OOD_SWEEP_MODELS: tuple[str, ...] = (
    "vera_full",
    "static_recursive",
    "small_gru",
    "small_transformer",
)

OOD_LENGTHS: tuple[int, ...] = (8, 12, 16, 20, 28, 36, 48)


def _assert_no_nans(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_nans(v, f"{path}[{idx}]")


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


def _train_model_for_sweep(
    model_name: str,
    task_name: str,
    cfg: Any,
    seed: int,
    epochs: int,
) -> tuple[Any, dict[str, Any]]:
    set_seed(seed)
    spec = get_task_spec(task_name, profile=cfg.project.profile)
    loaders = build_task_dataloaders(task_name=task_name, config=cfg, seed=seed, ood=False)
    model, supports_evo = _build_model_by_name(model_name, spec, cfg)

    controller = None
    tracker = None
    eval_mode = None
    if supports_evo:
        eval_mode = cfg.computation.halting_mode
        if cfg.evolution.enabled:
            tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
            controller = SelfEvolutionController(config=cfg)

    with tempfile.TemporaryDirectory(prefix="vera_v1_ood_") as tmp_dir:
        train_cfg = TrainConfig.from_vera_config(
            cfg,
            epochs=epochs,
            seed=seed,
            checkpoints_dir=tmp_dir,
            experiments_dir=tmp_dir,
            run_name=f"{task_name}_{model_name}_s{seed}",
            save_checkpoints=False,
            save_json_logs=False,
            measure_eval_latency=False,
            eval_halting_mode=eval_mode,
        )
        trainer = Trainer(
            model=model,
            task_spec=spec,
            config=cfg,
            train_config=train_cfg,
            evolution_controller=controller,
            contribution_tracker=tracker,
            track_every_n_batches=8,
        )
        metrics = trainer.fit(loaders["train"], loaders["val"], epochs=epochs)

    extra: dict[str, Any] = {
        "topology": model.serialize_topology() if hasattr(model, "serialize_topology") else None,
        "evolution_history": list(metrics.evolution_history),
        "node_utilities": {},
    }
    if isinstance(model, VERAModel) and tracker is not None:
        # Run 1 quick hooked probe pass so node utilities are populated for plot_graph_topology.
        model.train()
        batch = next(iter(loaders["val"]))
        out = model(batch, record_hooks=True)
        loss = TaskLossAdapter().compute_loss(out.logits, batch)
        loss.backward()
        tracker.step_ema(model.graph, mask=batch.attention_mask, loss_computed=True)
        model.zero_grad(set_to_none=True)
        utils = tracker.compute_utility_scores(model.graph)
        extra["node_utilities"] = {nid: float(nm.utility) for nid, nm in utils.items()}
        model.eval()

    return model, extra


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VERA v1.0.0 Final Suite.")
    parser.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tables-dir", type=str, default="results/tables")
    parser.add_argument("--figures-dir", type=str, default="results/figures")
    args = parser.parse_args()

    t_suite_start = time.perf_counter()
    configure_cpu_threads(4, 1)
    torch.set_num_threads(4)

    tables_dir = Path(args.tables_dir)
    figures_dir = Path(args.figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. BenchmarkRunner (4 tasks x 6 models x 3 seeds)
    bench_cfg = load_config(args.config)
    bench_cfg.training.lr = 0.003
    bench_cfg.evolution.warmup_epochs = 3
    bench_cfg.evolution.interval_epochs = 3
    bench_cfg.evolution.trial_steps = 10
    bench_cfg.evolution.ablation_probe_batches = 2

    print("=== [1/3] Running BenchmarkRunner (4 tasks x 6 models x 3 seeds) ===", flush=True)
    bench_runner = BenchmarkRunner(config=bench_cfg)
    bench_summary = bench_runner.run(
        tasks=BENCHMARK_TASKS,
        models=DEFAULT_BENCHMARK_MODELS,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        sample_overrides={"train": 1000, "val": 300, "test": 300, "ood_test": 300},
        output_dir=tables_dir,
    )
    _assert_no_nans(bench_summary)
    print(
        f"BenchmarkRunner complete in {bench_summary['metadata']['total_wall_sec']:.1f}s",
        flush=True,
    )

    # 2. AblationRunner (3 tasks x 6 ablations x 3 seeds)
    ab_cfg = load_config(args.config)
    ab_cfg.training.lr = 0.003
    ab_cfg.evolution.warmup_epochs = 2
    ab_cfg.evolution.interval_epochs = 3
    ab_cfg.evolution.trial_steps = 8
    ab_cfg.evolution.ablation_probe_batches = 2

    print("=== [2/3] Running AblationRunner (3 tasks x 6 ablations x 3 seeds) ===", flush=True)
    ab_runner = AblationRunner(config=ab_cfg)
    ab_summary = ab_runner.run(
        tasks=ABLATION_TASKS,
        ablations=DEFAULT_ABLATIONS,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        sample_overrides={"train": 800, "val": 250, "test": 250, "ood_test": 250},
        output_dir=tables_dir,
    )
    _assert_no_nans(ab_summary)
    print(
        f"AblationRunner complete in {ab_summary['metadata']['total_wall_sec']:.1f}s",
        flush=True,
    )

    # 3. OODLengthSweep (parity_cumulative & ood_length_gen across L=[8..48])
    print("=== [3/3] Running OODLengthSweep across L=[8, 12, 16, 20, 28, 36, 48] ===", flush=True)
    ood_cfg = load_config(args.config)
    ood_cfg.training.lr = 0.002
    ood_cfg.evolution.warmup_epochs = 3
    ood_cfg.evolution.interval_epochs = 3
    ood_cfg.evolution.trial_steps = 12
    ood_cfg.evolution.ablation_probe_batches = 2

    sweep = OODLengthSweep()
    ood_all_rows: list[dict[str, Any]] = []
    ood_by_task: dict[str, Any] = {}
    trained_parity_models: dict[str, Any] = {}
    parity_vera_extra: dict[str, Any] = {}

    for ood_task in OOD_SWEEP_TASKS:
        models_map: dict[str, Any] = {}
        for m_name in OOD_SWEEP_MODELS:
            trained_m, extra = _train_model_for_sweep(
                model_name=m_name,
                task_name=ood_task,
                cfg=ood_cfg,
                seed=42,
                epochs=10,
            )
            models_map[m_name] = trained_m
            if ood_task == "parity_cumulative" and m_name == "vera_full":
                parity_vera_extra = extra

        if ood_task == "parity_cumulative":
            trained_parity_models = models_map

        sweep_res = sweep.run(
            models_by_name=models_map,
            task_name=ood_task,
            lengths=OOD_LENGTHS,
            num_samples=100,
            batch_size=32,
            seed=42,
            profile=ood_cfg.project.profile,
            scale_t_with_length=True,
        )
        ood_by_task[ood_task] = sweep_res
        ood_all_rows.extend(sweep_res["rows"])

    ood_summary = {
        "metadata": {
            "vera_version": vera.__version__,
            "tasks": list(OOD_SWEEP_TASKS),
            "models": list(OOD_SWEEP_MODELS),
            "lengths": list(OOD_LENGTHS),
            "seed": 42,
            "epochs": 10,
        },
        "tasks": ood_by_task,
        "rows": ood_all_rows,
    }
    _assert_no_nans(ood_summary)
    (tables_dir / "ood_sweep_summary.json").write_text(
        json.dumps(ood_summary, indent=2), encoding="utf-8"
    )
    _write_csv(ood_all_rows, tables_dir / "ood_sweep_summary.csv")

    # 4. Generate ALL 6 300-DPI Matplotlib Figures in results/figures/
    print("=== [4/4] Generating 6 publication figures in results/figures/ ===", flush=True)

    # Fig 1: training_curves.png (seed=42 balanced_parens across 6 models)
    curve_runs = {
        r["variant"]: r["history"]
        for r in bench_summary["runs"]
        if r["task"] == "balanced_parens" and r["seed"] == 42
    }
    plot_training_curves(
        curve_runs,
        figures_dir / "training_curves.png",
        title="Training & Validation Curves (balanced_parens, seed=42)",
    )

    # Fig 2: architecture_evolution.png (vera_full evolution trajectories across benchmark tasks, seed=42)
    evo_runs = {
        r["task"]: r["evolution_history"]
        for r in bench_summary["runs"]
        if r["variant"] == "vera_full" and r["seed"] == 42 and r["evolution_history"]
    }
    if not evo_runs and parity_vera_extra.get("evolution_history"):
        evo_runs = {"parity_cumulative": parity_vera_extra["evolution_history"]}
    plot_architecture_evolution(
        evo_runs,
        figures_dir / "architecture_evolution.png",
        title="VERA Self-Evolution Trajectory Across Benchmark Tasks (seed=42)",
    )

    # Fig 3: graph_topology.png (evolved VERAModel DAG with NodeUtilities on parity_cumulative)
    topo_dict = parity_vera_extra.get("topology")
    if topo_dict is None and "vera_full" in trained_parity_models:
        topo_dict = trained_parity_models["vera_full"].serialize_topology()
    plot_graph_topology(
        topo_dict,
        figures_dir / "graph_topology.png",
        node_utilities=parity_vera_extra.get("node_utilities") or None,
        title="VERA Evolved ComputationalGraph DAG (parity_cumulative, v1.0.0)",
    )

    # Fig 4: halting_distribution.png (vera_full ID vs OOD and across tasks)
    halting_hists: dict[str, dict[str, int]] = {}
    for t_name in BENCHMARK_TASKS:
        t_runs = [
            r
            for r in bench_summary["runs"]
            if r["task"] == t_name and r["variant"] == "vera_full" and r["seed"] == 42
        ]
        if t_runs and t_runs[0].get("steps_histogram"):
            halting_hists[f"ID:{t_name}"] = t_runs[0]["steps_histogram"]

    # Add OOD vs ID comparison from parity_cumulative vera_full under HYBRID
    if "vera_full" in trained_parity_models:
        evaluator = Evaluator(measure_latency=False)
        p_spec = get_task_spec("parity_cumulative", profile="cpu_small")
        p_loaders = build_task_dataloaders("parity_cumulative", ood_cfg, seed=42, ood=True)
        id_rep = evaluator.evaluate(
            trained_parity_models["vera_full"], p_loaders["test"], p_spec, split="test", halting_mode="hybrid"
        )
        ood_rep = evaluator.evaluate(
            trained_parity_models["vera_full"],
            p_loaders["ood_test"],
            p_spec,
            split="ood_test",
            t_max_override=ood_cfg.computation.ood_t_max,
            halting_mode="hybrid",
        )
        if id_rep.steps_histogram:
            halting_hists["parity_ID(T<=6)"] = {str(k): v for k, v in id_rep.steps_histogram.items()}
        if ood_rep.steps_histogram:
            halting_hists["parity_OOD(T<=16)"] = {str(k): v for k, v in ood_rep.steps_histogram.items()}

    plot_halting_distribution(
        halting_hists,
        figures_dir / "halting_distribution.png",
        title="Adaptive Halting Step Distribution Across Tasks & ID/OOD Regimes",
    )

    # Fig 5: pareto_frontier.png (mean across 4 benchmark tasks per model)
    pareto_recs: list[dict[str, Any]] = []
    for m_name in DEFAULT_BENCHMARK_MODELS:
        m_aggs = [a for a in bench_summary["aggregated"] if a["variant"] == m_name]
        if not m_aggs:
            continue
        pareto_recs.append(
            {
                "label": m_name,
                "accuracy": sum(a["test_accuracy_mean"] for a in m_aggs) / len(m_aggs),
                "active_params": sum(a["active_params_mean"] for a in m_aggs) / len(m_aggs),
                "latency_ms": sum(a["latency_ms_mean"] for a in m_aggs) / len(m_aggs),
                "est_flops": sum(a["est_flops_mean"] for a in m_aggs) / len(m_aggs),
            }
        )
    plot_pareto_frontier(
        pareto_recs,
        figures_dir / "pareto_frontier.png",
        title="VERA Efficiency Pareto Frontier (Mean Across 4 Tasks, 3 Seeds)",
    )

    # Fig 6: ood_generalization.png (parity_cumulative L=[8..48])
    parity_ood_curves = {
        m_name: {row["length"]: row["accuracy"] for row in rows}
        for m_name, rows in ood_by_task["parity_cumulative"]["by_model"].items()
    }
    plot_ood_generalization(
        parity_ood_curves,
        figures_dir / "ood_generalization.png",
        id_max_len=16,
        title="OOD Length Generalization on parity_cumulative (L=8..48)",
    )

    total_wall = time.perf_counter() - t_suite_start
    print(f"\nCompleted VERA v1.0.0 Final Suite in {total_wall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
