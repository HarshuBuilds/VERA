"""Multi-seed benchmarking, ablation studies, and OOD length sweeps for VERA."""

from __future__ import annotations

import copy
import csv
from functools import lru_cache
import hashlib
import inspect
import json
import math
import random
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import vera

from vera.computation.halting import HaltingMode, normalize_halting_mode
from vera.data.base import SyntheticTaskDataset, TaskBatch, collate_task_batch
from vera.data.tasks import (
    _corrupt_dyck2_hard_negative,
    _make_cls_sample,
    _make_seq_sample,
    _sample_valid_dyck2,
    build_task_dataloaders,
    get_task_spec,
)
from vera.evaluation.evaluator import EvalReport, Evaluator
from vera.evolution.controller import (
    CandidateFn,
    EvolutionDecision,
    SelfEvolutionController,
)
from vera.evolution.metrics import ContributionTracker
from vera.models.baselines import MLPBaseline, StaticRecursiveModel, UnrolledResNet
from vera.models.vera_model import VERAModel
from vera.training.losses import TaskLossAdapter
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import configure_cpu_threads, count_active_params, get_rss_mb
from vera.utils.seed import set_seed

OOD_SUPPORTED_TASKS: set[str] = {"parity_cumulative", "ood_length_gen"}

DEFAULT_BENCHMARK_MODELS: tuple[str, ...] = (
    "vera_full",
    "static_recursive",
    "mlp",
    "unrolled_resnet",
    "small_gru",
    "small_transformer",
)

DEFAULT_ABLATIONS: tuple[str, ...] = (
    "vera_full",
    "no_evolution",
    "random_growth",
    "no_pruning",
    "fixed_depth_T4",
    "fixed_depth_T8",
)


def _load_vera_config(config: VERAConfig | str | Path) -> VERAConfig:
    if isinstance(config, VERAConfig):
        return copy.deepcopy(config)
    return load_config(config)


@lru_cache(maxsize=1)
def _get_git_sha() -> str:
    """Return current git HEAD commit SHA or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except Exception:
        pass
    return "unknown"


def _compute_config_sha256(cfg: VERAConfig) -> str:
    """Compute canonical SHA-256 digest of a VERAConfig."""
    raw = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _extract_dataset_sha256(dataloader: DataLoader[Any]) -> str:
    """Extract DatasetManifest SHA-256 or compute canonical SHA-256 over dataset samples."""
    ds = getattr(dataloader, "dataset", None)
    if ds is None:
        return ""
    manifest = getattr(ds, "manifest", None)
    if manifest is not None and getattr(manifest, "dataset_sha256", None):
        return str(manifest.dataset_sha256)
    direct_sha = getattr(ds, "dataset_sha256", None)
    if direct_sha:
        return str(direct_sha)
    samples = getattr(ds, "samples", None)
    if samples is not None:
        hasher = hashlib.sha256()
        for sample in samples:
            triple = []
            for key in ("inputs", "targets", "target_mask"):
                val = sample.get(key)
                if isinstance(val, torch.Tensor):
                    val = val.detach().cpu().tolist()
                triple.append(val)
            encoded = json.dumps(triple, separators=(",", ":"), sort_keys=True)
            hasher.update(encoded.encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()
    return hashlib.sha256(str(len(ds)).encode("utf-8")).hexdigest()


def _extract_dataset_manifests(loaders: dict[str, DataLoader[Any]]) -> dict[str, Any]:
    """Extract per-split manifest metadata or SHA-256 digests from built DataLoaders."""
    out: dict[str, Any] = {}
    for split_name, loader in loaders.items():
        ds = getattr(loader, "dataset", None)
        manifest = getattr(ds, "manifest", None) if ds is not None else None
        if manifest is not None and hasattr(manifest, "to_dict"):
            out[split_name] = manifest.to_dict()
        else:
            out[split_name] = {"split": split_name, "dataset_sha256": _extract_dataset_sha256(loader)}
    return out


def _apply_overrides(
    cfg: VERAConfig,
    seed: int,
    epochs: int | None = None,
    batch_size: int | None = None,
    sample_overrides: dict[str, int] | None = None,
) -> VERAConfig:
    run_cfg = copy.deepcopy(cfg)
    run_cfg.project.seed = int(seed)
    if epochs is not None:
        run_cfg.training.epochs = int(epochs)
    if batch_size is not None:
        run_cfg.training.batch_size = int(batch_size)
    if sample_overrides:
        if "train" in sample_overrides:
            run_cfg.data.train_samples = int(sample_overrides["train"])
        if "val" in sample_overrides:
            run_cfg.data.val_samples = int(sample_overrides["val"])
        if "evo_val" in sample_overrides:
            run_cfg.data.evo_val_samples = int(sample_overrides["evo_val"])
        if "hparam_val" in sample_overrides:
            run_cfg.data.hparam_val_samples = int(sample_overrides["hparam_val"])
        if "test" in sample_overrides:
            run_cfg.data.test_samples = int(sample_overrides["test"])
        if "final_test" in sample_overrides:
            run_cfg.data.final_test_samples = int(sample_overrides["final_test"])
        if "ood_test" in sample_overrides:
            run_cfg.data.ood_test_samples = int(sample_overrides["ood_test"])
    return run_cfg


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return 0.0, 0.0
    mean_v = float(sum(clean) / len(clean))
    std_v = float(statistics.stdev(clean)) if len(clean) > 1 else 0.0
    return mean_v, std_v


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


def _build_model_by_name(
    model_name: str, spec: Any, cfg: VERAConfig
) -> tuple[nn.Module, bool]:
    """Instantiate a model by canonical name and return `(model, supports_evolution)`."""
    key = model_name.lower()
    if key == "vera_full":
        return (
            VERAModel.from_task_spec(
                spec, cfg, halting_mode=cfg.computation.halting_mode
            ),
            True,
        )
    if key == "static_recursive":
        return StaticRecursiveModel.from_task_spec(spec, cfg), False
    if key in {"mlp", "mlp_baseline"}:
        return MLPBaseline.from_task_spec(spec, cfg), False
    if key == "unrolled_resnet":
        return UnrolledResNet.from_task_spec(spec, cfg), False
    if key == "small_gru":
        from vera.models.baselines import SmallGRUBaseline

        return SmallGRUBaseline.from_task_spec(spec, cfg), False
    if key == "small_transformer":
        from vera.models.baselines import SmallTransformerBaseline

        return SmallTransformerBaseline.from_task_spec(spec, cfg), False
    raise ValueError(f"Unknown benchmark model: {model_name!r}")


class _RandomGrowthController(SelfEvolutionController):
    """Ablation controller: applies one random valid structural edit without rollback."""

    def __init__(self, config: VERAConfig, seed: int = 42) -> None:
        super().__init__(config=config)
        self._rng = random.Random(int(seed) + 999)

    def evaluate_and_step(  # type: ignore[override]
        self,
        epoch: int,
        trigger: str,
        model: Any,
        optimizer: torch.optim.Optimizer,
        train_loader: Any,
        val_loader: Any,
        loss_adapter: TaskLossAdapter | None = None,
        tracker: ContributionTracker | None = None,
        device: str | torch.device = "cpu",
        candidate_overrides: Any = None,
        log_path: Any = None,
        train_loss: float | None = None,
        step: int | None = None,
    ) -> EvolutionDecision:
        adapter = loss_adapter or TaskLossAdapter()
        graph = model.graph

        base_val_loss, base_residuals, base_tokens, base_steps = self._evaluate_validation(
            model, val_loader, adapter, device
        )
        base_score = self.scorer.score(
            model,
            val_loss=base_val_loss,
            eval_steps=base_steps,
            batch_tokens=base_tokens,
            state_residuals=base_residuals,
        )
        base_params = count_active_params(model)
        base_nodes = len(graph.nodes)
        base_edges = len(graph.edge_weights)

        candidates = self.propose_candidates(model, tracker=None)
        self._rng.shuffle(candidates)

        chosen_op: str | None = None
        chosen_mut = None
        for op_name, apply_fn in candidates:
            snap = self.preserver.snapshot(model, optimizer)
            try:
                mut = apply_fn(model.graph)
            except Exception:
                continue
            self.preserver.restore(model, optimizer, snap, mutation_record=mut)
            chosen_op = op_name
            chosen_mut = mut
            break

        self.evolution_cycles_completed += 1
        self.last_evolve_epoch = int(epoch)
        if step is not None:
            self.last_evolve_step = int(step)
        for node in model.graph.nodes.values():
            node.age += 1

        after_val_loss, after_residuals, after_tokens, after_steps = self._evaluate_validation(
            model, val_loader, adapter, device
        )
        after_score = self.scorer.score(
            model,
            val_loss=after_val_loss,
            eval_steps=after_steps,
            batch_tokens=after_tokens,
            state_residuals=after_residuals,
        )

        decision = EvolutionDecision(
            cycle=self.evolution_cycles_completed,
            epoch=int(epoch),
            trigger=f"random_{trigger}",
            accepted=chosen_mut is not None,
            operator=chosen_op,
            reason="random_growth" if chosen_mut is not None else "no_candidates",
            score_before=float(base_score.total),
            score_after=float(after_score.total) if math.isfinite(after_score.total) else 1e6,
            val_loss_before=float(base_val_loss),
            val_loss_after=float(after_val_loss) if math.isfinite(after_val_loss) else 1e6,
            params_before=base_params,
            params_after=count_active_params(model),
            nodes_before=base_nodes,
            nodes_after=len(model.graph.nodes),
            edges_before=base_edges,
            edges_after=len(model.graph.edge_weights),
            candidates_evaluated=1 if chosen_mut is not None else 0,
            mutation_details=chosen_mut.to_dict() if chosen_mut is not None else {},
            score_breakdown_after=after_score.to_dict(),
        )
        self.decisions.append(decision)
        return decision


class _NoPruningController(SelfEvolutionController):
    """Ablation controller: allows growth and rewiring while disabling node/edge pruning."""

    def propose_candidates(
        self,
        model: nn.Module,
        tracker: ContributionTracker | None = None,
    ) -> list[tuple[str, CandidateFn]]:
        all_cands = super().propose_candidates(model, tracker=tracker)
        return [
            (op_name, fn)
            for op_name, fn in all_cands
            if op_name not in {"prune_node", "prune_edge"}
        ]


def _execute_single_run(
    task_name: str,
    variant_name: str,
    model: nn.Module,
    cfg: VERAConfig,
    seed: int,
    evaluator: Evaluator,
    controller: SelfEvolutionController | None = None,
    tracker: ContributionTracker | None = None,
    eval_halting_mode: str | None = None,
    checkpoints_dir: Path | None = None,
    save_checkpoints: bool = False,
) -> dict[str, Any]:
    set_seed(seed)
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)

    is_ood = task_name in OOD_SUPPORTED_TASKS or bool(cfg.data.five_split)
    spec = get_task_spec(task_name, profile=cfg.project.profile)
    loader_kwargs: dict[str, Any] = {
        "task_name": task_name,
        "config": cfg,
        "seed": seed,
        "ood": is_ood,
    }
    dl_params = inspect.signature(build_task_dataloaders).parameters
    if "five_split" in dl_params:
        loader_kwargs["five_split"] = bool(cfg.data.five_split)
    if "v2_mode" in dl_params:
        loader_kwargs["v2_mode"] = bool(cfg.data.v2_mode)
    loaders = build_task_dataloaders(**loader_kwargs)

    train_loader = loaders["train"]
    if "evo_val" in loaders or "hparam_val" in loaders or "final_test" in loaders:
        evo_val_loader: DataLoader[Any] | None = loaders.get(
            "evo_val", loaders.get("val", loaders.get("hparam_val"))
        )
        val_loader = loaders.get("hparam_val", loaders.get("val", evo_val_loader))
        test_loader = loaders.get("final_test", loaders.get("test"))
        val_split_name = "hparam_val" if "hparam_val" in loaders else "val"
        test_split_name = "final_test" if "final_test" in loaders else "test"
    else:
        evo_val_loader = None
        val_loader = loaders["val"]
        test_loader = loaders["test"]
        val_split_name = "val"
        test_split_name = "test"

    dataset_manifests = _extract_dataset_manifests(loaders)
    dataset_splits_sha256 = {
        split_k: str(info.get("dataset_sha256", ""))
        for split_k, info in dataset_manifests.items()
    }
    dataset_sha256 = dataset_splits_sha256.get(
        test_split_name, next(iter(dataset_splits_sha256.values()), "")
    )

    init_params = count_active_params(model)
    init_graph = getattr(model, "graph", None)
    init_nodes = len(init_graph.nodes) if init_graph is not None and hasattr(init_graph, "nodes") else 0
    init_edges = (
        len(init_graph.edge_weights)
        if init_graph is not None and hasattr(init_graph, "edge_weights")
        else 0
    )

    with tempfile.TemporaryDirectory(prefix="vera_bench_") as tmp_dir:
        ckpt_target_dir = str(checkpoints_dir) if save_checkpoints and checkpoints_dir else tmp_dir
        train_cfg = TrainConfig.from_vera_config(
            cfg,
            epochs=cfg.training.epochs,
            seed=seed,
            checkpoints_dir=ckpt_target_dir,
            experiments_dir=tmp_dir,
            run_name=f"{task_name}_{variant_name}_s{seed}",
            save_checkpoints=save_checkpoints,
            save_json_logs=False,
            measure_eval_latency=False,
            eval_halting_mode=eval_halting_mode,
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
        trainer.dataset_manifests = dataset_manifests

        t0 = time.perf_counter()
        train_metrics = trainer.fit(
            train_loader,
            val_loader,
            epochs=cfg.training.epochs,
            evo_val_loader=evo_val_loader,
        )
        train_wall_sec = time.perf_counter() - t0

    val_rep: EvalReport = evaluator.evaluate(
        model, val_loader, spec, split=val_split_name, halting_mode=eval_halting_mode
    )
    test_rep: EvalReport = evaluator.evaluate(
        model, test_loader, spec, split=test_split_name, halting_mode=eval_halting_mode
    )

    ood_rep: EvalReport | None = None
    if is_ood and "ood_test" in loaders:
        ood_t = cfg.computation.ood_t_max if hasattr(model, "graph") or isinstance(model, StaticRecursiveModel) else None
        ood_rep = evaluator.evaluate(
            model,
            loaders["ood_test"],
            spec,
            split="ood_test",
            t_max_override=ood_t,
            halting_mode=eval_halting_mode,
        )

    final_params = count_active_params(model)
    # Audit A4 fix: always resolve model.graph dynamically after training/rollbacks.
    curr_graph = getattr(model, "graph", None)
    final_nodes = len(curr_graph.nodes) if curr_graph is not None and hasattr(curr_graph, "nodes") else 0
    final_edges = (
        len(curr_graph.edge_weights)
        if curr_graph is not None and hasattr(curr_graph, "edge_weights")
        else 0
    )
    evo_hist = list(train_metrics.evolution_history)

    return {
        "task": task_name,
        "variant": variant_name,
        "seed": int(seed),
        "vera_version": vera.__version__,
        "git_sha": _get_git_sha(),
        "config_sha256": _compute_config_sha256(cfg),
        "dataset_sha256": dataset_sha256,
        "dataset_splits_sha256": dataset_splits_sha256,
        "five_split": bool(cfg.data.five_split),
        "val_split": val_split_name,
        "test_split": test_split_name,
        "best_epoch": int(train_metrics.best_epoch),
        "val_loss": float(val_rep.loss),
        "val_accuracy": float(val_rep.primary_metric),
        "test_loss": float(test_rep.loss),
        "test_accuracy": float(test_rep.primary_metric),
        "test_exact_match": float(test_rep.exact_match),
        "ood_accuracy": float(ood_rep.primary_metric) if ood_rep is not None else None,
        "ood_exact_match": float(ood_rep.exact_match) if ood_rep is not None else None,
        "mean_steps": float(test_rep.mean_steps),
        "std_steps": float(test_rep.std_steps),
        "compute_savings_vs_tmax": float(test_rep.compute_savings_vs_tmax),
        "steps_histogram": {str(k): v for k, v in test_rep.steps_histogram.items()},
        "init_params": int(init_params),
        "active_params": int(final_params),
        "est_flops": int(test_rep.est_flops),
        "latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
        "rss_mb": float(max(train_metrics.peak_rss_mb, test_rep.peak_rss_mb, get_rss_mb())),
        "train_wall_sec": float(train_wall_sec),
        "init_nodes": int(init_nodes),
        "final_nodes": int(final_nodes),
        "init_edges": int(init_edges),
        "final_edges": int(final_edges),
        "accepted_mutations": int(sum(1 for ev in evo_hist if ev.get("accepted"))),
        "rejected_mutations": int(sum(1 for ev in evo_hist if not ev.get("accepted"))),
        "history": {
            "epochs": train_metrics.epochs,
            "train_loss": train_metrics.train_loss,
            "val_loss": train_metrics.val_loss,
            "val_metric": train_metrics.val_metric,
            "node_count": train_metrics.node_count,
            "active_params": train_metrics.active_params,
        },
        "evolution_history": evo_hist,
    }


def _aggregate_group(
    task_name: str, variant_name: str, group_runs: list[dict[str, Any]]
) -> dict[str, Any]:
    acc_m, acc_s = _mean_std([r["test_accuracy"] for r in group_runs])
    ex_m, ex_s = _mean_std([r["test_exact_match"] for r in group_runs])
    loss_m, loss_s = _mean_std([r["test_loss"] for r in group_runs])
    ood_vals = [r["ood_accuracy"] for r in group_runs if r["ood_accuracy"] is not None]
    ood_m, ood_s = _mean_std(ood_vals) if ood_vals else (None, None)
    st_m, st_s = _mean_std([r["mean_steps"] for r in group_runs])
    sav_m, sav_s = _mean_std([r["compute_savings_vs_tmax"] for r in group_runs])
    par_m, par_s = _mean_std([r["active_params"] for r in group_runs])
    flp_m, flp_s = _mean_std([r["est_flops"] for r in group_runs])
    lat_m, lat_s = _mean_std([r["latency_ms_per_sample"] for r in group_runs])
    wall_m, wall_s = _mean_std([r["train_wall_sec"] for r in group_runs])
    rss_m, _ = _mean_std([r["rss_mb"] for r in group_runs])
    nodes_m, _ = _mean_std([r["final_nodes"] for r in group_runs])

    return {
        "task": task_name,
        "variant": variant_name,
        "num_seeds": len(group_runs),
        "test_accuracy_mean": acc_m,
        "test_accuracy_std": acc_s,
        "test_exact_match_mean": ex_m,
        "test_exact_match_std": ex_s,
        "test_loss_mean": loss_m,
        "test_loss_std": loss_s,
        "ood_accuracy_mean": ood_m,
        "ood_accuracy_std": ood_s,
        "mean_steps_mean": st_m,
        "mean_steps_std": st_s,
        "compute_savings_mean": sav_m,
        "compute_savings_std": sav_s,
        "active_params_mean": par_m,
        "active_params_std": par_s,
        "est_flops_mean": flp_m,
        "est_flops_std": flp_s,
        "latency_ms_mean": lat_m,
        "latency_ms_std": lat_s,
        "rss_mb_mean": rss_m,
        "final_nodes_mean": nodes_m,
        "train_wall_sec_mean": wall_m,
        "train_wall_sec_std": wall_s,
    }


class BenchmarkRunner:
    """Runs multi-seed model comparisons across tasks and exports CSV/JSON summaries."""

    def __init__(
        self,
        config: VERAConfig | str | Path = "configs/cpu_small.yaml",
        evaluator: Evaluator | None = None,
    ) -> None:
        self.base_config = _load_vera_config(config)
        self.evaluator = evaluator or Evaluator(measure_latency=True, latency_runs=3)

    def run(
        self,
        tasks: Sequence[str],
        models: Sequence[str] = DEFAULT_BENCHMARK_MODELS,
        seeds: Sequence[int] = (42, 123, 456),
        epochs: int | None = None,
        batch_size: int | None = None,
        sample_overrides: dict[str, int] | None = None,
        output_dir: str | Path = "results/tables",
        checkpoints_dir: str | Path | None = None,
        save_checkpoints: bool = False,
    ) -> dict[str, Any]:
        """Execute all `(task, model, seed)` runs, aggregate mean±std, and export files."""
        t_start = time.perf_counter()
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        ckpt_root = Path(checkpoints_dir) if checkpoints_dir is not None else None

        runs: list[dict[str, Any]] = []
        aggregated: list[dict[str, Any]] = []

        for task_name in tasks:
            for model_name in models:
                group_runs: list[dict[str, Any]] = []
                for seed in seeds:
                    run_cfg = _apply_overrides(
                        self.base_config,
                        seed=int(seed),
                        epochs=epochs,
                        batch_size=batch_size,
                        sample_overrides=sample_overrides,
                    )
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
                        seed=int(seed),
                        evaluator=self.evaluator,
                        controller=controller,
                        tracker=tracker,
                        eval_halting_mode=eval_mode,
                        checkpoints_dir=ckpt_root,
                        save_checkpoints=save_checkpoints,
                    )
                    runs.append(rec)
                    group_runs.append(rec)

                aggregated.append(_aggregate_group(task_name, model_name, group_runs))

        summary = {
            "metadata": {
                "profile": self.base_config.project.profile,
                "vera_version": vera.__version__,
                "git_sha": _get_git_sha(),
                "config_sha256": _compute_config_sha256(self.base_config),
                "five_split": bool(self.base_config.data.five_split),
                "tasks": list(tasks),
                "models": list(models),
                "seeds": [int(s) for s in seeds],
                "epochs": int(epochs or self.base_config.training.epochs),
                "batch_size": int(batch_size or self.base_config.training.batch_size),
                "total_wall_sec": float(time.perf_counter() - t_start),
            },
            "aggregated": aggregated,
            "runs": runs,
        }

        json_path = out_root / "benchmark_summary.json"
        csv_path = out_root / "benchmark_summary.csv"
        runs_csv_path = out_root / "benchmark_runs.csv"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _write_csv(aggregated, csv_path)
        flat_runs = [
            {
                k: v
                for k, v in r.items()
                if k
                not in {
                    "history",
                    "evolution_history",
                    "steps_histogram",
                    "dataset_splits_sha256",
                }
            }
            for r in runs
        ]
        _write_csv(flat_runs, runs_csv_path)
        summary["artifacts"] = {
            "json": str(json_path),
            "csv": str(csv_path),
            "runs_csv": str(runs_csv_path),
        }
        return summary


class AblationRunner:
    """Runs multi-seed ablation variants against `vera_full` and computes deltas."""

    def __init__(
        self,
        config: VERAConfig | str | Path = "configs/cpu_small.yaml",
        evaluator: Evaluator | None = None,
    ) -> None:
        self.base_config = _load_vera_config(config)
        self.evaluator = evaluator or Evaluator(measure_latency=True, latency_runs=3)

    @staticmethod
    def _configure_ablation(
        ablation_name: str, spec: Any, cfg: VERAConfig, seed: int
    ) -> tuple[VERAModel, SelfEvolutionController | None, ContributionTracker | None, str]:
        if ablation_name not in DEFAULT_ABLATIONS:
            raise ValueError(
                f"Unknown ablation {ablation_name!r}; expected one of {DEFAULT_ABLATIONS}"
            )

        ab_cfg = copy.deepcopy(cfg)
        controller: SelfEvolutionController | None = None
        tracker: ContributionTracker | None = None

        if ablation_name == "no_evolution":
            ab_cfg.evolution.enabled = False
            ab_cfg.computation.halting_mode = "hybrid"
        elif ablation_name == "fixed_depth_T4":
            ab_cfg.computation.halting_mode = "fixed"
            ab_cfg.computation.t_max = 4
        elif ablation_name == "fixed_depth_T8":
            ab_cfg.computation.halting_mode = "fixed"
            ab_cfg.computation.t_max = 8
        else:
            ab_cfg.evolution.enabled = True
            ab_cfg.computation.halting_mode = "hybrid"

        model = VERAModel.from_task_spec(
            spec, ab_cfg, halting_mode=ab_cfg.computation.halting_mode
        )
        if ab_cfg.evolution.enabled:
            tracker = ContributionTracker(utility_weights=ab_cfg.evolution.utility_weights)
            if ablation_name == "random_growth":
                controller = _RandomGrowthController(ab_cfg, seed=seed)
            elif ablation_name == "no_pruning":
                controller = _NoPruningController(ab_cfg)
            else:
                controller = SelfEvolutionController(ab_cfg)

        return model, controller, tracker, ab_cfg.computation.halting_mode

    def run(
        self,
        tasks: Sequence[str],
        ablations: Sequence[str] = DEFAULT_ABLATIONS,
        seeds: Sequence[int] = (42, 123, 456),
        epochs: int | None = None,
        batch_size: int | None = None,
        sample_overrides: dict[str, int] | None = None,
        output_dir: str | Path = "results/tables",
        checkpoints_dir: str | Path | None = None,
        save_checkpoints: bool = False,
    ) -> dict[str, Any]:
        """Run selected ablations across tasks & seeds and compute deltas vs `vera_full`."""
        t_start = time.perf_counter()
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        ckpt_root = Path(checkpoints_dir) if checkpoints_dir is not None else None

        runs: list[dict[str, Any]] = []
        aggregated: list[dict[str, Any]] = []

        for task_name in tasks:
            task_aggs: dict[str, dict[str, Any]] = {}
            for ab_name in ablations:
                group_runs: list[dict[str, Any]] = []
                for seed in seeds:
                    run_cfg = _apply_overrides(
                        self.base_config,
                        seed=int(seed),
                        epochs=epochs,
                        batch_size=batch_size,
                        sample_overrides=sample_overrides,
                    )
                    spec = get_task_spec(task_name, profile=run_cfg.project.profile)
                    model, controller, tracker, eval_mode = self._configure_ablation(
                        ab_name, spec, run_cfg, int(seed)
                    )
                    # Sync modified t_max for fixed_depth_T4 / T8 into run_cfg.
                    run_cfg.computation.t_max = int(model.t_steps)
                    run_cfg.computation.halting_mode = eval_mode

                    rec = _execute_single_run(
                        task_name=task_name,
                        variant_name=ab_name,
                        model=model,
                        cfg=run_cfg,
                        seed=int(seed),
                        evaluator=self.evaluator,
                        controller=controller,
                        tracker=tracker,
                        eval_halting_mode=eval_mode,
                        checkpoints_dir=ckpt_root,
                        save_checkpoints=save_checkpoints,
                    )
                    runs.append(rec)
                    group_runs.append(rec)

                agg = _aggregate_group(task_name, ab_name, group_runs)
                task_aggs[ab_name] = agg
                aggregated.append(agg)

            ref = task_aggs.get("vera_full")
            for agg in task_aggs.values():
                if ref is not None:
                    agg["delta_accuracy_vs_full"] = float(
                        agg["test_accuracy_mean"] - ref["test_accuracy_mean"]
                    )
                    agg["delta_params_vs_full"] = float(
                        agg["active_params_mean"] - ref["active_params_mean"]
                    )
                    agg["delta_flops_vs_full"] = float(
                        agg["est_flops_mean"] - ref["est_flops_mean"]
                    )
                    agg["delta_steps_vs_full"] = float(
                        agg["mean_steps_mean"] - ref["mean_steps_mean"]
                    )
                else:
                    agg["delta_accuracy_vs_full"] = 0.0
                    agg["delta_params_vs_full"] = 0.0
                    agg["delta_flops_vs_full"] = 0.0
                    agg["delta_steps_vs_full"] = 0.0

        summary = {
            "metadata": {
                "profile": self.base_config.project.profile,
                "vera_version": vera.__version__,
                "git_sha": _get_git_sha(),
                "config_sha256": _compute_config_sha256(self.base_config),
                "five_split": bool(self.base_config.data.five_split),
                "tasks": list(tasks),
                "ablations": list(ablations),
                "seeds": [int(s) for s in seeds],
                "epochs": int(epochs or self.base_config.training.epochs),
                "batch_size": int(batch_size or self.base_config.training.batch_size),
                "total_wall_sec": float(time.perf_counter() - t_start),
            },
            "aggregated": aggregated,
            "runs": runs,
        }

        json_path = out_root / "ablation_summary.json"
        csv_path = out_root / "ablation_summary.csv"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _write_csv(aggregated, csv_path)
        summary["artifacts"] = {
            "json": str(json_path),
            "csv": str(csv_path),
        }
        return summary


class OODLengthSweep:
    """Evaluates trained models across variable sequence lengths L for OOD generalization."""

    def __init__(self, evaluator: Evaluator | None = None) -> None:
        self.evaluator = evaluator or Evaluator(measure_latency=True, latency_runs=2)

    @staticmethod
    def build_fixed_length_loader(
        task_name: str,
        length: int,
        num_samples: int = 100,
        batch_size: int = 32,
        seed: int = 42,
        profile: str = "cpu_small",
    ) -> DataLoader[TaskBatch]:
        """Generate a deterministic evaluation DataLoader at exact sequence length `L`."""
        spec = get_task_spec(task_name, profile=profile)
        rng = random.Random(int(seed) + int(length) * 1009)
        samples: list[dict[str, Any]] = []

        if task_name == "parity_cumulative":
            for _ in range(num_samples):
                seq = [rng.randint(0, 1) for _ in range(length)]
                parity: list[int] = []
                acc = 0
                for bit in seq:
                    acc ^= bit
                    parity.append(acc)
                samples.append(_make_seq_sample(seq, parity, [1.0] * length, spec))
        elif task_name == "ood_length_gen":
            for _ in range(num_samples):
                inputs: list[int] = []
                targets: list[int] = []
                stack: list[int] = []
                running_sum = 0
                for pos in range(length):
                    rem = length - 1 - pos
                    if len(stack) > rem:
                        tok = stack.pop()
                    elif stack and rng.random() < 0.25:
                        tok = stack.pop()
                    elif len(stack) + 1 <= rem and rng.random() < 0.30:
                        if rng.random() < 0.5:
                            tok = 5
                            stack.append(6)
                        else:
                            tok = 7
                            stack.append(8)
                    else:
                        tok = rng.randint(0, 4)
                        running_sum = (running_sum + tok) % 5
                    inputs.append(tok)
                    targets.append(running_sum + 5 * (len(stack) % 2))
                samples.append(_make_seq_sample(inputs, targets, [1.0] * length, spec))
        elif task_name == "balanced_parens":
            half_len = max(2, length // 2)
            for idx in range(num_samples):
                seq = _sample_valid_dyck2(rng, half_len)
                if idx % 2 == 1:
                    seq = _corrupt_dyck2_hard_negative(rng, seq)
                    label = 0
                else:
                    label = 1
                samples.append(_make_cls_sample(seq, label, spec))
        else:
            raise ValueError(
                f"OODLengthSweep supports parity_cumulative, ood_length_gen, balanced_parens; got {task_name!r}"
            )

        ds = SyntheticTaskDataset(spec=spec, samples=samples, split=f"ood_L{length}", seed=seed)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_task_batch,
        )

    def evaluate_model(
        self,
        model: nn.Module,
        model_name: str,
        task_name: str,
        lengths: Sequence[int] = (8, 12, 16, 20, 28, 36, 48),
        num_samples: int = 100,
        batch_size: int = 32,
        seed: int = 42,
        profile: str = "cpu_small",
        eval_t_max: int | None = None,
        halting_mode: str | None = None,
        scale_t_with_length: bool = True,
        base_train_len: int = 16,
        base_t_max: int = 6,
        max_ood_t: int = 24,
    ) -> list[dict[str, Any]]:
        """Sweep a single trained model over `lengths` and return per-length records."""
        spec = get_task_spec(task_name, profile=profile)
        is_recursive = isinstance(model, (VERAModel, StaticRecursiveModel))
        rows: list[dict[str, Any]] = []

        for length in lengths:
            loader = self.build_fixed_length_loader(
                task_name=task_name,
                length=int(length),
                num_samples=num_samples,
                batch_size=batch_size,
                seed=seed,
                profile=profile,
            )
            t_override: int | None = None
            if is_recursive:
                if eval_t_max is not None:
                    t_override = int(eval_t_max)
                elif scale_t_with_length:
                    scaled = math.ceil(base_t_max * float(length) / max(1, base_train_len))
                    t_override = min(int(max_ood_t), max(int(base_t_max), int(scaled)))

            rep = self.evaluator.evaluate(
                model=model,
                dataloader=loader,
                task_spec=spec,
                split=f"L_{length}",
                t_max_override=t_override,
                halting_mode=halting_mode,
            )
            rows.append(
                {
                    "model": model_name,
                    "task": task_name,
                    "length": int(length),
                    "eval_t_max": int(t_override) if t_override is not None else int(rep.mean_steps),
                    "accuracy": float(rep.primary_metric),
                    "exact_match": float(rep.exact_match),
                    "loss": float(rep.loss),
                    "mean_steps": float(rep.mean_steps),
                    "latency_ms_per_sample": float(rep.latency_ms_per_sample),
                    "active_params": int(rep.active_params),
                }
            )
        return rows

    def run(
        self,
        models_by_name: dict[str, nn.Module],
        task_name: str,
        lengths: Sequence[int] = (8, 12, 16, 20, 28, 36, 48),
        num_samples: int = 100,
        batch_size: int = 32,
        seed: int = 42,
        profile: str = "cpu_small",
        eval_t_max: int | None = None,
        halting_mode: str | None = None,
        scale_t_with_length: bool = True,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run OOD length sweep across all models in `models_by_name`."""
        all_rows: list[dict[str, Any]] = []
        by_model: dict[str, list[dict[str, Any]]] = {}
        for m_name, model in models_by_name.items():
            m_rows = self.evaluate_model(
                model=model,
                model_name=m_name,
                task_name=task_name,
                lengths=lengths,
                num_samples=num_samples,
                batch_size=batch_size,
                seed=seed,
                profile=profile,
                eval_t_max=eval_t_max,
                halting_mode=halting_mode,
                scale_t_with_length=scale_t_with_length,
            )
            by_model[m_name] = m_rows
            all_rows.extend(m_rows)

        result: dict[str, Any] = {
            "task": task_name,
            "lengths": [int(l) for l in lengths],
            "by_model": by_model,
            "rows": all_rows,
        }
        if output_dir is not None:
            out_root = Path(output_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            j_path = out_root / f"ood_sweep_{task_name}.json"
            c_path = out_root / f"ood_sweep_{task_name}.csv"
            j_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            _write_csv(all_rows, c_path)
            result["artifacts"] = {"json": str(j_path), "csv": str(c_path)}
        return result


__all__ = [
    "AblationRunner",
    "BenchmarkRunner",
    "DEFAULT_ABLATIONS",
    "DEFAULT_BENCHMARK_MODELS",
    "OODLengthSweep",
]
