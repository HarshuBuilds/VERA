"""Run Phase 3 (v0.3.0) Self-Evolution Controller vs Fixed & Random-No-Rollback studies on CPU."""

from __future__ import annotations

import argparse
import json
import math
import random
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
from vera.evolution.controller import (
    ArchitectureScorer,
    EvolutionDecision,
    OptimizerStatePreserver,
    SelfEvolutionController,
)
from vera.evolution.metrics import ContributionTracker
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint, save_checkpoint
from vera.training.losses import TaskLossAdapter
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import configure_cpu_threads, count_active_params, get_rss_mb
from vera.utils.seed import set_seed

PHASE3_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "modular_arithmetic",
    "sorting",
    "balanced_parens",
    "grid_symbolic",
)

MINIMAL_INIT_TYPES: list[str] = [
    "low_rank_ffn",
    "token_conv_mix",
    "global_ctx_mix",
]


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


class RandomNoRollbackController(SelfEvolutionController):
    """Ablation controller: applies 1 random valid mutation per interval WITHOUT scoring/rollback."""

    def __init__(self, config: VERAConfig, seed: int = 42) -> None:
        super().__init__(config=config)
        self._rng = random.Random(seed + 999)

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
    ) -> EvolutionDecision:
        adapter = loss_adapter or TaskLossAdapter()
        graph = model.graph

        base_val_loss, base_residuals, base_tokens = self._evaluate_validation(
            model, val_loader, adapter, device
        )
        base_score = self.scorer.score(
            model,
            val_loss=base_val_loss,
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
        for node in model.graph.nodes.values():
            node.age += 1

        after_val_loss, after_residuals, after_tokens = self._evaluate_validation(
            model, val_loader, adapter, device
        )
        after_score = self.scorer.score(
            model,
            val_loss=after_val_loss,
            batch_tokens=after_tokens,
            state_residuals=after_residuals,
        )

        decision = EvolutionDecision(
            cycle=self.evolution_cycles_completed,
            epoch=int(epoch),
            trigger=f"random_{trigger}",
            accepted=chosen_mut is not None,
            operator=chosen_op,
            reason="random_no_rollback" if chosen_mut is not None else "no_candidates",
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


def _build_condition_model(condition: str, spec: Any, cfg: VERAConfig) -> VERAModel:
    if condition == "vera_fixed":
        return VERAModel.from_task_spec(spec, cfg)
    return VERAModel(
        input_kind=spec.input_kind,
        output_dim=spec.output_dim,
        task_mode=spec.task_mode,
        hidden_dim=cfg.model.hidden_dim,
        vocab_size=spec.vocab_size,
        input_dim=spec.input_dim,
        pos_mode=spec.pos_mode,
        damping=cfg.model.damping,
        max_step_embed=cfg.model.max_step_embed,
        t_steps=cfg.computation.t_max,
        init_node_types=MINIMAL_INIT_TYPES,
        default_rank=cfg.model.graph.default_rank,
    )


def run_suite(
    config_path: str | Path = "configs/cpu_small.yaml",
    tasks: tuple[str, ...] = PHASE3_TASKS,
    epochs: int = 14,
    batch_size: int = 64,
    seed: int = 42,
    warmup_epochs: int = 3,
    interval_epochs: int = 2,
    trial_steps: int = 15,
    num_candidates: int = 3,
    checkpoints_dir: str | Path = "checkpoints/v0.3.0",
    output_json: str | Path = "results/v0.3.0/evolution_summary.json",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    cfg.training.epochs = int(epochs)
    cfg.training.batch_size = int(batch_size)
    cfg.project.seed = int(seed)
    cfg.evolution.warmup_epochs = int(warmup_epochs)
    cfg.evolution.interval_epochs = int(interval_epochs)
    cfg.evolution.trial_steps = int(trial_steps)
    cfg.evolution.num_candidates = int(num_candidates)

    configure_cpu_threads(4, 1)
    torch.set_num_threads(4)

    ckpt_root = Path(checkpoints_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    evaluator = Evaluator(measure_latency=True, latency_runs=3)
    suite_t0 = time.perf_counter()
    tasks_out: dict[str, Any] = {}

    conditions = ("vera_fixed", "vera_evolve", "vera_random_no_rollback")

    with tempfile.TemporaryDirectory(prefix="vera_p3_") as tmp_dir:
        for task_name in tasks:
            if task_name not in TASK_REGISTRY:
                raise ValueError(f"Unknown task: {task_name}")
            task_t0 = time.perf_counter()
            spec = get_task_spec(task_name, profile=cfg.project.profile)
            loaders = build_task_dataloaders(task_name=task_name, config=cfg, seed=seed, ood=False)

            cond_out: dict[str, Any] = {}
            for cond in conditions:
                set_seed(seed)
                model = _build_condition_model(cond, spec, cfg)
                init_params = count_active_params(model)
                init_nodes = len(model.graph.nodes)
                init_edges = len(model.graph.edge_weights)

                tracker: ContributionTracker | None = None
                controller: SelfEvolutionController | None = None
                if cond == "vera_evolve":
                    tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
                    controller = SelfEvolutionController(config=cfg)
                elif cond == "vera_random_no_rollback":
                    controller = RandomNoRollbackController(config=cfg, seed=seed)

                run_name = f"{task_name}_{cond}"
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
                    evolution_controller=controller,
                    contribution_tracker=tracker,
                    track_every_n_batches=8,
                )

                t0 = time.perf_counter()
                metrics = trainer.fit(loaders["train"], loaders["val"], epochs=epochs)
                wall_sec = time.perf_counter() - t0

                best_src = Path(metrics.best_checkpoint_path or "")
                best_dst = ckpt_root / f"{task_name}_{cond}_best.pt"
                shutil.copy2(best_src, best_dst)

                loaded = load_checkpoint(best_dst, restore_rng=False)
                best_model = loaded["model"]
                val_rep = evaluator.evaluate(best_model, loaders["val"], spec, split="val")
                test_rep = evaluator.evaluate(best_model, loaders["test"], spec, split="test")

                # Final model state metrics (after all evolution cycles)
                final_params = count_active_params(model)
                final_nodes = len(model.graph.nodes)
                final_edges = len(model.graph.edge_weights)

                evo_hist = list(metrics.evolution_history)
                accepted_cnt = sum(1 for ev in evo_hist if ev.get("accepted"))
                rejected_cnt = sum(1 for ev in evo_hist if not ev.get("accepted"))
                score_traj = [
                    {
                        "cycle": ev.get("cycle"),
                        "epoch": ev.get("epoch"),
                        "operator": ev.get("operator"),
                        "accepted": ev.get("accepted"),
                        "score_before": ev.get("score_before"),
                        "score_after": ev.get("score_after"),
                    }
                    for ev in evo_hist
                ]

                entry = {
                    "condition": cond,
                    "checkpoint_path": str(best_dst.as_posix()),
                    "best_epoch": int(metrics.best_epoch),
                    "val_loss": float(val_rep.loss),
                    "val_accuracy": float(val_rep.primary_metric),
                    "test_loss": float(test_rep.loss),
                    "test_accuracy": float(test_rep.primary_metric),
                    "test_exact_match": float(test_rep.exact_match),
                    "test_metrics": test_rep.metrics,
                    "init_params": int(init_params),
                    "best_params": int(test_rep.active_params),
                    "final_params": int(final_params),
                    "init_nodes": int(init_nodes),
                    "final_nodes": int(final_nodes),
                    "init_edges": int(init_edges),
                    "final_edges": int(final_edges),
                    "best_topology": best_model.serialize_topology(),
                    "final_topology": model.serialize_topology(),
                    "evolution_cycles": len(evo_hist),
                    "accepted_mutations": int(accepted_cnt),
                    "rejected_mutations": int(rejected_cnt),
                    "score_trajectory": score_traj,
                    "evolution_history": evo_hist,
                    "est_flops": int(test_rep.est_flops),
                    "latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
                    "rss_mb": float(max(metrics.peak_rss_mb, test_rep.peak_rss_mb, get_rss_mb())),
                    "train_wall_sec": float(wall_sec),
                    "history": {
                        "epochs": metrics.epochs,
                        "val_loss": metrics.val_loss,
                        "val_metric": metrics.val_metric,
                        "node_count": metrics.node_count,
                        "active_params": metrics.active_params,
                    },
                }
                cond_out[cond] = entry

                print(
                    f"[{task_name} | {cond}] "
                    f"nodes={init_nodes}->{final_nodes} edges={init_edges}->{final_edges} "
                    f"params={init_params}->{final_params} "
                    f"acc/rej={accepted_cnt}/{rejected_cnt} "
                    f"test={entry['test_accuracy']:.4f} exact={entry['test_exact_match']:.4f} "
                    f"val_loss={entry['val_loss']:.4f} wall={wall_sec:.1f}s",
                    flush=True,
                )

            tasks_out[task_name] = {
                "task_spec": spec.to_dict(),
                "task_wall_sec": float(time.perf_counter() - task_t0),
                "conditions": cond_out,
            }

    total_wall = time.perf_counter() - suite_t0
    summary = {
        "metadata": {
            "vera_version": vera.__version__,
            "config_path": str(config_path),
            "profile": cfg.project.profile,
            "seed": int(seed),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(cfg.training.lr),
            "weight_decay": float(cfg.training.weight_decay),
            "t_steps": int(cfg.computation.t_max),
            "warmup_epochs": int(warmup_epochs),
            "interval_epochs": int(interval_epochs),
            "trial_steps": int(trial_steps),
            "num_candidates": int(num_candidates),
            "num_threads": 4,
            "command": " ".join(sys.argv),
            "total_wall_sec": float(total_wall),
        },
        "tasks": tasks_out,
    }

    _assert_no_nans(summary)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 evolution summary to {out_path} in {total_wall:.1f}s", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VERA v0.3.0 Phase 3 evolution suite.")
    parser.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    parser.add_argument("--tasks", nargs="+", default=list(PHASE3_TASKS))
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--interval-epochs", type=int, default=2)
    parser.add_argument("--trial-steps", type=int, default=15)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints/v0.3.0")
    parser.add_argument(
        "--output-json", type=str, default="results/v0.3.0/evolution_summary.json"
    )
    args = parser.parse_args()

    run_suite(
        config_path=args.config,
        tasks=tuple(args.tasks),
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        warmup_epochs=args.warmup_epochs,
        interval_epochs=args.interval_epochs,
        trial_steps=args.trial_steps,
        num_candidates=args.num_candidates,
        checkpoints_dir=args.checkpoints_dir,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
