"""Run VERA V2.0.3 evolution comparison and rollback safety benchmark on CPU."""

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
from torch.optim import AdamW
from torch.utils.data import DataLoader

import vera
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation.benchmarks import (
    _apply_overrides,
    _compute_config_sha256,
    _extract_dataset_manifests,
    _get_git_sha,
)
from vera.evaluation.evaluator import EvalReport, Evaluator
from vera.evolution.controller import (
    ArchitectureScorer,
    ScoreBreakdown,
    SelfEvolutionController,
)
from vera.evolution.learned_controller import LearnedEvolutionController
from vera.evolution.metrics import ContributionTracker
from vera.evolution.plasticity import StructuralPlasticity
from vera.models.graph import ComputationalGraph, INPUT_NODE, NodeType, OUTPUT_NODE
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint
from vera.training.losses import TaskLossAdapter
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import (
    configure_cpu_threads,
    count_active_params,
    count_total_params,
    get_rss_mb,
)
from vera.utils.seed import set_seed

V2_EVOLUTION_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "modular_arithmetic",
    "grid_symbolic",
)

EVOLUTION_VARIANTS: tuple[str, ...] = (
    "no_evolution",
    "rule_based_v2",
    "learned_controller_exp",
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


def _run_single_evolution_experiment(
    task_name: str,
    variant_name: str,
    cfg: VERAConfig,
    seed: int,
    evaluator: Evaluator,
    min_eval_window: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train and evaluate one (task, variant) using strictly separated 5-split loaders."""
    t_run_start = time.perf_counter()
    set_seed(seed)
    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)

    spec = get_task_spec(task_name, profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        task_name=task_name,
        config=cfg,
        seed=seed,
        ood=True,
        five_split=True,
        v2_mode=True,
    )
    train_loader: DataLoader[Any] = loaders["train"]
    evo_val_loader: DataLoader[Any] = loaders["evo_val"]
    hparam_val_loader: DataLoader[Any] = loaders["hparam_val"]
    final_test_loader: DataLoader[Any] = loaders["final_test"]
    ood_test_loader: DataLoader[Any] = loaders["ood_test"]

    dataset_manifests = _extract_dataset_manifests(loaders)
    dataset_splits_sha256 = {
        split_k: str(info.get("dataset_sha256", ""))
        for split_k, info in dataset_manifests.items()
    }
    dataset_sha256 = dataset_splits_sha256.get("final_test", "")

    run_cfg = copy.deepcopy(cfg)
    learned_ctrl: LearnedEvolutionController | None = None
    controller: SelfEvolutionController | None = None
    tracker: ContributionTracker | None = None

    if variant_name == "no_evolution":
        run_cfg.evolution.enabled = False
    elif variant_name == "rule_based_v2":
        run_cfg.evolution.enabled = True
        tracker = ContributionTracker(utility_weights=run_cfg.evolution.utility_weights)
        controller = SelfEvolutionController(
            config=run_cfg,
            min_eval_window=min_eval_window,
        )
    elif variant_name == "learned_controller_exp":
        run_cfg.evolution.enabled = True
        tracker = ContributionTracker(utility_weights=run_cfg.evolution.utility_weights)
        learned_ctrl = LearnedEvolutionController(seed=seed, deterministic=True)
        controller = SelfEvolutionController(
            config=run_cfg,
            min_eval_window=min_eval_window,
            learned_controller=learned_ctrl,
        )
    else:
        raise ValueError(f"Unknown V2.0.3 variant: {variant_name!r}")

    eval_halting_mode = run_cfg.computation.halting_mode
    model = VERAModel.from_task_spec(spec, run_cfg, halting_mode=eval_halting_mode)
    init_params = count_active_params(model)
    init_nodes = len(model.graph.nodes)
    init_edges = len(model.graph.edge_weights)

    with tempfile.TemporaryDirectory(prefix="vera_v203_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            run_cfg,
            epochs=run_cfg.training.epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"{task_name}_{variant_name}_s{seed}",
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
            evolution_controller=controller,
            contribution_tracker=tracker,
            track_every_n_batches=8,
        )
        trainer.dataset_manifests = dataset_manifests

        t_train0 = time.perf_counter()
        train_metrics = trainer.fit(
            train_loader=train_loader,
            val_loader=hparam_val_loader,
            epochs=run_cfg.training.epochs,
            evo_val_loader=evo_val_loader,
        )
        train_wall_sec = float(time.perf_counter() - t_train0)

        end_nodes = len(model.graph.nodes)
        end_edges = len(model.graph.edge_weights)
        end_active_params = count_active_params(model)

        # Select best checkpoint strictly via hparam_val (zero test leakage).
        if train_metrics.best_checkpoint_path and Path(train_metrics.best_checkpoint_path).is_file():
            load_checkpoint(
                train_metrics.best_checkpoint_path,
                model=model,
                restore_rng=False,
                map_location=trainer.device,
            )

    hval_rep: EvalReport = evaluator.evaluate(
        model, hparam_val_loader, spec, split="hparam_val", halting_mode=eval_halting_mode
    )
    test_rep: EvalReport = evaluator.evaluate(
        model, final_test_loader, spec, split="final_test", halting_mode=eval_halting_mode
    )
    ood_rep: EvalReport = evaluator.evaluate(
        model,
        ood_test_loader,
        spec,
        split="ood_test",
        t_max_override=run_cfg.computation.ood_t_max,
        halting_mode=eval_halting_mode,
    )

    final_active_params = count_active_params(model)
    final_total_params = count_total_params(model)
    final_nodes = len(model.graph.nodes)
    final_edges = len(model.graph.edge_weights)
    run_wall_sec = float(time.perf_counter() - t_run_start)
    peak_rss_mb = float(
        max(
            train_metrics.peak_rss_mb,
            hval_rep.peak_rss_mb,
            test_rep.peak_rss_mb,
            ood_rep.peak_rss_mb,
            get_rss_mb(),
        )
    )

    evo_hist = list(train_metrics.evolution_history)
    accepted_decisions = sum(1 for ev in evo_hist if ev.get("accepted"))
    keep_decisions = sum(1 for ev in evo_hist if ev.get("operator") == "keep")
    rejected_decisions = sum(
        1 for ev in evo_hist if not ev.get("accepted") and ev.get("operator") != "keep"
    )

    learned_stats: dict[str, Any] | None = None
    if learned_ctrl is not None:
        learned_stats = {
            "param_count": int(learned_ctrl.param_count()),
            "total_decisions": int(learned_ctrl.total_decisions),
            "update_count": int(learned_ctrl.update_count),
            "action_counts": dict(learned_ctrl.action_counts),
            "action_reward_sums": {
                k: float(v) for k, v in learned_ctrl.action_reward_sums.items()
            },
            "reward_history": [float(r) for r in learned_ctrl.reward_history],
            "decision_log": list(learned_ctrl.decision_log),
        }

    run_record: dict[str, Any] = {
        "task": task_name,
        "variant": variant_name,
        "seed": int(seed),
        "vera_version": vera.__version__,
        "git_sha": _get_git_sha(),
        "config_sha256": _compute_config_sha256(run_cfg),
        "dataset_sha256": dataset_sha256,
        "dataset_splits_sha256": dataset_splits_sha256,
        "five_split": True,
        "evolution_enabled": bool(run_cfg.evolution.enabled),
        "controller_type": variant_name,
        "best_epoch": int(train_metrics.best_epoch),
        "best_checkpoint_selection_split": "hparam_val",
        "evolution_eval_split": "evo_val" if run_cfg.evolution.enabled else None,
        "hparam_val_loss": float(hval_rep.loss),
        "hparam_val_accuracy": float(hval_rep.primary_metric),
        "hparam_val_exact_match": float(hval_rep.exact_match),
        "hparam_val_mean_steps": float(hval_rep.mean_steps),
        "final_test_loss": float(test_rep.loss),
        "final_test_accuracy": float(test_rep.primary_metric),
        "final_test_exact_match": float(test_rep.exact_match),
        "final_test_mean_steps": float(test_rep.mean_steps),
        "compute_savings_vs_tmax": float(test_rep.compute_savings_vs_tmax),
        "ood_test_loss": float(ood_rep.loss),
        "ood_test_accuracy": float(ood_rep.primary_metric),
        "ood_test_exact_match": float(ood_rep.exact_match),
        "ood_test_mean_steps": float(ood_rep.mean_steps),
        "init_params": int(init_params),
        "active_params": int(final_active_params),
        "total_params": int(final_total_params),
        "end_of_training_active_params": int(end_active_params),
        "init_nodes": int(init_nodes),
        "final_nodes": int(final_nodes),
        "end_of_training_nodes": int(end_nodes),
        "init_edges": int(init_edges),
        "final_edges": int(final_edges),
        "end_of_training_edges": int(end_edges),
        "evolution_cycles": int(len(evo_hist)),
        "accepted_decisions": int(accepted_decisions),
        "rejected_decisions": int(rejected_decisions),
        "keep_decisions": int(keep_decisions),
        "cooldowns_remaining": dict(controller.cooldowns) if controller is not None else {},
        "est_flops": int(test_rep.est_flops),
        "latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
        "peak_rss_mb": peak_rss_mb,
        "train_wall_sec": train_wall_sec,
        "run_wall_sec": run_wall_sec,
        "learned_controller_stats": learned_stats,
        "history": {
            "epochs": train_metrics.epochs,
            "train_loss": train_metrics.train_loss,
            "val_loss": train_metrics.val_loss,
            "val_metric": train_metrics.val_metric,
            "val_exact_match": train_metrics.val_exact_match,
            "node_count": train_metrics.node_count,
            "active_params": train_metrics.active_params,
        },
        "evolution_history": evo_hist,
    }

    flat_row: dict[str, Any] = {
        "task": task_name,
        "variant": variant_name,
        "seed": int(seed),
        "vera_version": vera.__version__,
        "evolution_enabled": bool(run_cfg.evolution.enabled),
        "best_epoch": int(train_metrics.best_epoch),
        "init_params": int(init_params),
        "active_params": int(final_active_params),
        "init_nodes": int(init_nodes),
        "final_nodes": int(final_nodes),
        "node_transition": f"{init_nodes}->{final_nodes}",
        "init_edges": int(init_edges),
        "final_edges": int(final_edges),
        "end_of_training_nodes": int(end_nodes),
        "end_of_training_edges": int(end_edges),
        "evolution_cycles": int(len(evo_hist)),
        "accepted_decisions": int(accepted_decisions),
        "rejected_decisions": int(rejected_decisions),
        "keep_decisions": int(keep_decisions),
        "hparam_val_loss": float(hval_rep.loss),
        "hparam_val_accuracy": float(hval_rep.primary_metric),
        "hparam_val_exact_match": float(hval_rep.exact_match),
        "final_test_loss": float(test_rep.loss),
        "final_test_accuracy": float(test_rep.primary_metric),
        "final_test_exact_match": float(test_rep.exact_match),
        "ood_test_loss": float(ood_rep.loss),
        "ood_test_accuracy": float(ood_rep.primary_metric),
        "ood_test_exact_match": float(ood_rep.exact_match),
        "mean_steps": float(test_rep.mean_steps),
        "compute_savings_vs_tmax": float(test_rep.compute_savings_vs_tmax),
        "latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
        "peak_rss_mb": peak_rss_mb,
        "train_wall_sec": train_wall_sec,
        "run_wall_sec": run_wall_sec,
        "dataset_sha256": dataset_sha256,
    }
    return run_record, flat_row


def _run_rollback_safety_check(
    base_cfg: VERAConfig,
    seed: int = 42,
    min_eval_window: int = 2,
) -> dict[str, Any]:
    """Verify rollback safety against deliberately unstable and regressing mutations."""
    set_seed(seed)
    cfg = copy.deepcopy(base_cfg)
    cfg.evolution.enabled = True
    cfg.evolution.trial_steps = 5
    cfg.evolution.cooldown_cycles = 2

    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        task_name="parity_cumulative",
        config=cfg,
        seed=seed,
        ood=True,
        five_split=True,
        v2_mode=True,
    )
    model = VERAModel.from_task_spec(spec, cfg, halting_mode=cfg.computation.halting_mode)

    non_graph_params = [
        p for name, p in model.named_parameters() if not name.startswith("core.graph.") and p.requires_grad
    ]
    graph_params = [p for p in model.graph.parameters() if p.requires_grad]
    optimizer = AdamW(
        [
            {"params": non_graph_params, "lr": 1e-3, "weight_decay": 0.0},
            {"params": graph_params, "lr": 3e-3, "weight_decay": 0.01},
        ]
    )

    adapter = TaskLossAdapter()
    model.train()
    train_iter = iter(loaders["train"])
    for _ in range(8):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(loaders["train"])
            batch = next(train_iter)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss = adapter.compute_loss(out.logits, batch)
        loss.backward()
        optimizer.step()

    scorer = ArchitectureScorer.from_config(cfg)
    observed_scores: list[ScoreBreakdown] = []
    orig_score_fn = scorer.score

    def _spy_score(*args: Any, **kwargs: Any) -> ScoreBreakdown:
        bd = orig_score_fn(*args, **kwargs)
        observed_scores.append(bd)
        return bd

    scorer.score = _spy_score  # type: ignore[method-assign]
    ctrl = SelfEvolutionController(cfg, scorer=scorer, min_eval_window=min_eval_window)

    def _run_case(case_name: str, candidate_fn: Any) -> dict[str, Any]:
        observed_scores.clear()
        base_topology = copy.deepcopy(model.serialize_topology())
        base_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        base_nodes = len(model.graph.nodes)
        base_edges = len(model.graph.edge_weights)
        base_params = count_active_params(model)
        base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

        decision = ctrl.evaluate_and_step(
            epoch=3 if case_name == "instability_nan" else 6,
            trigger="safety_check",
            model=model,
            optimizer=optimizer,
            train_loader=loaders["train"],
            val_loader=loaders["evo_val"],
            loss_adapter=adapter,
            candidate_overrides=[("add_node", candidate_fn)],
        )

        # observed_scores[0] = baseline, observed_scores[1] = candidate pre-rollback
        cand_bd = observed_scores[1] if len(observed_scores) >= 2 else None
        after_weights = model.state_dict()
        keys_match = set(base_weights.keys()) == set(after_weights.keys())
        max_weight_diff = (
            max(
                float((base_weights[k] - after_weights[k].detach().cpu()).abs().max().item())
                for k in base_weights
            )
            if keys_match
            else float("inf")
        )
        restored_topology = model.serialize_topology()
        topology_exact = (
            len(restored_topology["nodes"]) == len(base_topology["nodes"])
            and len(restored_topology["edges"]) == len(base_topology["edges"])
            and restored_topology["edges"] == base_topology["edges"]
            and [
                (n["node_id"], n["node_type"], n["rank"], n["topo_order"])
                for n in restored_topology["nodes"]
            ]
            == [
                (n["node_id"], n["node_type"], n["rank"], n["topo_order"])
                for n in base_topology["nodes"]
            ]
        )
        after_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        cand_total = (
            "inf"
            if (cand_bd is not None and not math.isfinite(cand_bd.total))
            else (float(cand_bd.total) if cand_bd is not None else None)
        )
        cand_val_loss = (
            "inf"
            if (cand_bd is not None and not math.isfinite(cand_bd.val_loss))
            else (float(cand_bd.val_loss) if cand_bd is not None else None)
        )

        return {
            "case": case_name,
            "accepted": bool(decision.accepted),
            "rollback_trigger": str(decision.reason),
            "operator": decision.operator,
            "score_before": float(decision.score_before),
            "candidate_score_before_rollback": cand_total,
            "candidate_val_loss_before_rollback": cand_val_loss,
            "candidate_instability_penalty": (
                float(cand_bd.instability_penalty) if cand_bd is not None else None
            ),
            "score_after_rollback": float(decision.score_after),
            "val_loss_before": float(decision.val_loss_before),
            "val_loss_after_rollback": float(decision.val_loss_after),
            "nodes_before": int(base_nodes),
            "nodes_after_rollback": int(len(model.graph.nodes)),
            "edges_before": int(base_edges),
            "edges_after_rollback": int(len(model.graph.edge_weights)),
            "params_before": int(base_params),
            "params_after_rollback": int(count_active_params(model)),
            "topology_restored_exact": bool(topology_exact),
            "param_keys_match": bool(keys_match),
            "max_param_diff_after_rollback": float(max_weight_diff),
            "optimizer_param_groups_before": len(base_lrs),
            "optimizer_param_groups_after": len(after_lrs),
            "optimizer_lrs_preserved": bool(base_lrs == after_lrs),
            "cooldown_set_for_add_node": int(ctrl.cooldowns.get("add_node", 0)),
        }

    # Case 1: Deliberately unstable NaN edge-weight mutation
    def _unstable_nan_mutation(g: ComputationalGraph) -> Any:
        mut = StructuralPlasticity.add_node_zero_init(
            g, INPUT_NODE, OUTPUT_NODE, NodeType.CAUSAL_GATED, rank=16
        )
        ek = mut.added_param_names[-1].split(".", 1)[1]
        with torch.no_grad():
            g.edge_weights[ek].fill_(float("nan"))
        return mut

    # Case 2: Deliberately regressing high-magnitude perturbation mutation
    def _regressing_mutation(g: ComputationalGraph) -> Any:
        mut = StructuralPlasticity.add_node_zero_init(
            g, INPUT_NODE, OUTPUT_NODE, NodeType.LOW_RANK_FFN, rank=16
        )
        nid = mut.details["new_node_id"]
        ek = mut.added_param_names[-1].split(".", 1)[1]
        with torch.no_grad():
            for p in g.nodes[nid].parameters():
                p.normal_(mean=0.0, std=2.5)
            g.edge_weights[ek].fill_(5.0)
        return mut

    case_instability = _run_case("instability_nan", _unstable_nan_mutation)
    # Clear cooldown to execute the second independent rollback check on the same controller
    ctrl.cooldowns.clear()
    case_regression = _run_case("score_regression", _regressing_mutation)

    return {
        "task": "parity_cumulative",
        "eval_split": "evo_val",
        "cases": [case_instability, case_regression],
        "all_rollbacks_safe": bool(
            not case_instability["accepted"]
            and not case_regression["accepted"]
            and case_instability["topology_restored_exact"]
            and case_regression["topology_restored_exact"]
            and case_instability["max_param_diff_after_rollback"] == 0.0
            and case_regression["max_param_diff_after_rollback"] == 0.0
            and case_instability["optimizer_lrs_preserved"]
            and case_regression["optimizer_lrs_preserved"]
        ),
    }


def _summarize_hparam_val_selection(
    runs: list[dict[str, Any]],
    tasks: tuple[str, ...],
    variants: tuple[str, ...],
) -> dict[str, Any]:
    """Rank variants strictly on hparam_val (never final_test/ood_test)."""
    summary_by_variant: dict[str, dict[str, Any]] = {}
    for vname in variants:
        v_runs = [r for r in runs if r["variant"] == vname]
        n = max(1, len(v_runs))
        summary_by_variant[vname] = {
            "num_tasks": len(v_runs),
            "mean_hparam_val_primary_metric": sum(r["hparam_val_accuracy"] for r in v_runs) / n,
            "mean_hparam_val_exact_match": sum(r["hparam_val_exact_match"] for r in v_runs) / n,
            "mean_hparam_val_loss": sum(r["hparam_val_loss"] for r in v_runs) / n,
            "mean_final_test_primary_metric": sum(r["final_test_accuracy"] for r in v_runs) / n,
            "mean_final_test_exact_match": sum(r["final_test_exact_match"] for r in v_runs) / n,
            "mean_ood_test_primary_metric": sum(r["ood_test_accuracy"] for r in v_runs) / n,
            "mean_ood_test_exact_match": sum(r["ood_test_exact_match"] for r in v_runs) / n,
            "mean_active_params": sum(r["active_params"] for r in v_runs) / n,
            "mean_final_nodes": sum(r["final_nodes"] for r in v_runs) / n,
            "mean_final_edges": sum(r["final_edges"] for r in v_runs) / n,
            "total_accepted_decisions": sum(r["accepted_decisions"] for r in v_runs),
            "total_rejected_decisions": sum(r["rejected_decisions"] for r in v_runs),
            "total_keep_decisions": sum(r["keep_decisions"] for r in v_runs),
            "mean_train_wall_sec": sum(r["train_wall_sec"] for r in v_runs) / n,
            "mean_run_wall_sec": sum(r["run_wall_sec"] for r in v_runs) / n,
            "peak_rss_mb": max((r["peak_rss_mb"] for r in v_runs), default=0.0),
            "task_wins_hparam_val": 0,
        }

    for task_name in tasks:
        t_runs = [r for r in runs if r["task"] == task_name]
        if not t_runs:
            continue
        best = max(
            t_runs,
            key=lambda r: (
                r["hparam_val_accuracy"],
                r["hparam_val_exact_match"],
                -r["hparam_val_loss"],
            ),
        )
        summary_by_variant[best["variant"]]["task_wins_hparam_val"] += 1

    ranked = sorted(
        variants,
        key=lambda v: (
            summary_by_variant[v]["mean_hparam_val_primary_metric"],
            summary_by_variant[v]["mean_hparam_val_exact_match"],
            -summary_by_variant[v]["mean_hparam_val_loss"],
        ),
        reverse=True,
    )
    return {
        "selection_split": "hparam_val",
        "criterion": (
            "Highest mean hparam_val primary_metric across Benchmarks A, B, E, F; "
            "tie-broken by mean hparam_val exact_match and lowest mean hparam_val loss."
        ),
        "recommended_variant": ranked[0] if ranked else None,
        "runner_up_variant": ranked[1] if len(ranked) > 1 else None,
        "ranking": ranked,
        "summary_by_variant": summary_by_variant,
    }


def run_v2_0_3_evolution_bench(
    config_path: str | Path = "configs/v2_cpu_small.yaml",
    output_dir: str | Path = "results/v2/v2.0.3",
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 0.003,
    train_samples: int = 1000,
    evo_val_samples: int = 200,
    hparam_val_samples: int = 200,
    final_test_samples: int = 200,
    ood_test_samples: int = 200,
    warmup_epochs: int = 3,
    interval_epochs: int = 2,
    trial_steps: int = 15,
    min_eval_window: int = 2,
    tasks: tuple[str, ...] = V2_EVOLUTION_TASKS,
    variants: tuple[str, ...] = EVOLUTION_VARIANTS,
) -> dict[str, Any]:
    """Execute the full V2.0.3 evolution benchmark and rollback safety verification."""
    t_suite_start = time.perf_counter()
    base_cfg = load_config(config_path)
    sample_overrides = {
        "train": train_samples,
        "evo_val": evo_val_samples,
        "hparam_val": hparam_val_samples,
        "final_test": final_test_samples,
        "ood_test": ood_test_samples,
    }
    cfg = _apply_overrides(
        base_cfg,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        sample_overrides=sample_overrides,
    )
    cfg.training.lr = float(lr)
    cfg.evolution.warmup_epochs = int(warmup_epochs)
    cfg.evolution.interval_epochs = int(interval_epochs)
    cfg.evolution.trial_steps = int(trial_steps)

    configure_cpu_threads(cfg.runtime.num_threads, cfg.runtime.interop_threads)
    evaluator = Evaluator(measure_latency=True, latency_runs=4)

    runs: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []

    for task_name in tasks:
        for variant_name in variants:
            rec, flat = _run_single_evolution_experiment(
                task_name=task_name,
                variant_name=variant_name,
                cfg=cfg,
                seed=seed,
                evaluator=evaluator,
                min_eval_window=min_eval_window,
            )
            runs.append(rec)
            flat_rows.append(flat)
            print(
                f"[V2.0.3] {task_name:20s} | {variant_name:22s} | "
                f"hval={rec['hparam_val_accuracy']:.4f}/{rec['hparam_val_exact_match']:.4f} | "
                f"test={rec['final_test_accuracy']:.4f}/{rec['final_test_exact_match']:.4f} | "
                f"ood={rec['ood_test_accuracy']:.4f}/{rec['ood_test_exact_match']:.4f} | "
                f"nodes={rec['init_nodes']}->{rec['final_nodes']} edges={rec['final_edges']} | "
                f"acc/rej/keep={rec['accepted_decisions']}/{rec['rejected_decisions']}/{rec['keep_decisions']} | "
                f"params={rec['active_params']} | wall={rec['run_wall_sec']:.1f}s",
                flush=True,
            )

    rollback_check = _run_rollback_safety_check(
        cfg, seed=seed, min_eval_window=min_eval_window
    )
    selection = _summarize_hparam_val_selection(runs, tasks=tasks, variants=variants)

    summary: dict[str, Any] = {
        "metadata": {
            "milestone": "V2.0.3",
            "vera_version": vera.__version__,
            "git_sha": _get_git_sha(),
            "profile": cfg.project.profile,
            "config_path": str(config_path),
            "config_sha256": _compute_config_sha256(cfg),
            "five_split": True,
            "v2_mode": True,
            "seed": int(seed),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "sample_counts": sample_overrides,
            "evolution_params": {
                "warmup_epochs": int(warmup_epochs),
                "interval_epochs": int(interval_epochs),
                "trial_steps": int(trial_steps),
                "min_eval_window": int(min_eval_window),
                "cooldown_cycles": int(cfg.evolution.cooldown_cycles),
                "grace_period_cycles": int(cfg.evolution.grace_period_cycles),
            },
            "tasks": list(tasks),
            "variants": list(variants),
            "total_wall_sec": float(time.perf_counter() - t_suite_start),
            "peak_rss_mb": float(max([r["peak_rss_mb"] for r in runs] + [get_rss_mb()])),
        },
        "selection": selection,
        "rollback_safety_check": rollback_check,
        "runs": runs,
    }
    _assert_finite(summary)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "evolution_comparison.json"
    csv_path = out_root / "evolution_comparison.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(flat_rows, csv_path)

    print(
        f"\n[V2.0.3] Selection (hparam_val): recommended={selection['recommended_variant']} "
        f"(runner_up={selection['runner_up_variant']}) | "
        f"rollback_safe={rollback_check['all_rollbacks_safe']} | "
        f"total_wall={summary['metadata']['total_wall_sec']:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run VERA V2.0.3 evolution comparison and rollback safety benchmark."
    )
    parser.add_argument("--config", default="configs/v2_cpu_small.yaml")
    parser.add_argument("--output-dir", default="results/v2/v2.0.3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--eval-samples", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--interval-epochs", type=int, default=2)
    parser.add_argument("--trial-steps", type=int, default=15)
    parser.add_argument("--min-eval-window", type=int, default=2)
    parser.add_argument("--tasks", nargs="+", default=list(V2_EVOLUTION_TASKS))
    parser.add_argument("--variants", nargs="+", default=list(EVOLUTION_VARIANTS))
    args = parser.parse_args()

    run_v2_0_3_evolution_bench(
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
        warmup_epochs=args.warmup_epochs,
        interval_epochs=args.interval_epochs,
        trial_steps=args.trial_steps,
        min_eval_window=args.min_eval_window,
        tasks=tuple(args.tasks),
        variants=tuple(args.variants),
    )


if __name__ == "__main__":
    main()
