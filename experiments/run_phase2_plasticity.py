"""Run Phase 2 (v0.2.0) VERAModel baseline & structural plasticity studies on CPU."""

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
import torch.nn as nn

import vera
from vera.data.tasks import TASK_REGISTRY, build_task_dataloaders, get_task_spec
from vera.evaluation.evaluator import Evaluator
from vera.evolution.metrics import ContributionTracker
from vera.evolution.plasticity import StructuralPlasticity
from vera.models.graph import INPUT_NODE, NodeType, OUTPUT_NODE, parse_edge_key
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint, save_checkpoint
from vera.training.losses import TaskLossAdapter
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import configure_cpu_threads, count_active_params, get_rss_mb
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

STUDY_B_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "sorting",
    "balanced_parens",
    "grid_symbolic",
)

OOD_TASKS: set[str] = {"parity_cumulative", "ood_length_gen"}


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


def _load_v1_reference(path: str | Path = "results/v0.1.0/baseline_summary.json") -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _rebuild_adamw_preserving_state(
    model: nn.Module,
    old_optimizer: torch.optim.AdamW,
    old_param_map: dict[int, str],
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Create a fresh AdamW on current parameters while preserving moments for retained names."""
    old_sd = old_optimizer.state_dict()
    old_sd_state = old_sd.get("state", {})
    saved_by_name: dict[str, dict[str, Any]] = {}
    for live_g, sd_g in zip(old_optimizer.param_groups, old_sd.get("param_groups", [])):
        for p_obj, sd_idx in zip(live_g["params"], sd_g["params"]):
            if sd_idx in old_sd_state and id(p_obj) in old_param_map:
                saved_by_name[old_param_map[id(p_obj)]] = old_sd_state[sd_idx]

    new_opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for name, p in model.named_parameters():
        if name in saved_by_name:
            saved = saved_by_name[name]
            copied: dict[str, Any] = {}
            ok_shapes = True
            for k, v in saved.items():
                if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape != p.shape:
                    ok_shapes = False
                    break
                copied[k] = v.clone() if isinstance(v, torch.Tensor) else v
            if ok_shapes:
                new_opt.state[p] = copied
    return new_opt


def _eval_val_loss(
    model: VERAModel,
    val_loader: Any,
    loss_adapter: TaskLossAdapter,
    ablate_node_id: str | None = None,
    max_batches: int | None = None,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_samples = 0
    try:
        with torch.no_grad():
            for idx, batch in enumerate(val_loader):
                if max_batches is not None and idx >= max_batches:
                    break
                out = model(batch, ablate_node_id=ablate_node_id)
                loss = loss_adapter.compute_loss(out.logits, batch)
                bs = batch.batch_size
                total_loss += float(loss.item()) * bs
                total_samples += bs
    finally:
        if was_training:
            model.train()
    return total_loss / max(1, total_samples)


def run_study_a(
    cfg: VERAConfig,
    tasks: tuple[str, ...],
    epochs: int,
    seed: int,
    ckpt_root: Path,
    v1_ref: dict[str, Any],
) -> dict[str, Any]:
    """Study A: Static 4-node VERAModel across all 7 tasks vs v0.1.0 StaticRecursiveModel."""
    evaluator = Evaluator(measure_latency=True, latency_runs=3)
    out: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="vera_p2_a_") as tmp_dir:
        for task_name in tasks:
            is_ood = task_name in OOD_TASKS
            spec = get_task_spec(task_name, profile=cfg.project.profile)
            loaders = build_task_dataloaders(
                task_name=task_name, config=cfg, seed=seed, ood=is_ood
            )

            set_seed(seed)
            model = VERAModel.from_task_spec(spec, cfg)
            run_name = f"{task_name}_VERAModel"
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
            trainer = Trainer(model=model, task_spec=spec, config=cfg, train_config=train_cfg)

            t0 = time.perf_counter()
            metrics = trainer.fit(loaders["train"], loaders["val"], epochs=epochs)
            train_wall_sec = time.perf_counter() - t0

            best_src = Path(metrics.best_checkpoint_path or "")
            best_dst = ckpt_root / f"{task_name}_VERAModel_best.pt"
            shutil.copy2(best_src, best_dst)

            loaded = load_checkpoint(best_dst, restore_rng=False)
            best_model = loaded["model"]

            val_rep = evaluator.evaluate(best_model, loaders["val"], spec, split="val")
            test_rep = evaluator.evaluate(best_model, loaders["test"], spec, split="test")

            ood_rep = None
            ood_t16_rep = None
            if is_ood and "ood_test" in loaders:
                ood_rep = evaluator.evaluate(best_model, loaders["ood_test"], spec, split="ood_test")
                ood_t16_rep = evaluator.evaluate(
                    best_model,
                    loaders["ood_test"],
                    spec,
                    split="ood_test_t16",
                    t_max_override=cfg.computation.ood_t_max,
                )

            v1_static = (
                v1_ref.get("tasks", {})
                .get(task_name, {})
                .get("models", {})
                .get("StaticRecursiveModel", {})
            )

            entry: dict[str, Any] = {
                "checkpoint_path": str(best_dst.as_posix()),
                "topology": best_model.serialize_topology(),
                "best_epoch": int(metrics.best_epoch),
                "val_loss": float(val_rep.loss),
                "val_accuracy": float(val_rep.primary_metric),
                "test_loss": float(test_rep.loss),
                "test_accuracy": float(test_rep.primary_metric),
                "test_exact_match": float(test_rep.exact_match),
                "test_metrics": test_rep.metrics,
                "ood_accuracy": float(ood_rep.primary_metric) if ood_rep else None,
                "ood_exact_match": float(ood_rep.exact_match) if ood_rep else None,
                "ood_t16_accuracy": float(ood_t16_rep.primary_metric) if ood_t16_rep else None,
                "ood_t16_exact_match": float(ood_t16_rep.exact_match) if ood_t16_rep else None,
                "active_params": int(test_rep.active_params),
                "est_flops": int(test_rep.est_flops),
                "latency_ms_per_sample": float(test_rep.latency_ms_per_sample),
                "rss_mb": float(max(metrics.peak_rss_mb, test_rep.peak_rss_mb, get_rss_mb())),
                "train_wall_sec": float(train_wall_sec),
                "v1_static_comparison": (
                    {
                        "v1_test_accuracy": float(v1_static["test_accuracy"]),
                        "delta_test_accuracy": float(
                            test_rep.primary_metric - v1_static["test_accuracy"]
                        ),
                        "v1_active_params": int(v1_static["active_params"]),
                        "v1_train_wall_sec": float(v1_static["train_wall_sec"]),
                        "speedup_ratio": float(
                            v1_static["train_wall_sec"] / max(1e-6, train_wall_sec)
                        ),
                        "v1_latency_ms": float(v1_static["latency_ms_per_sample"]),
                    }
                    if v1_static
                    else None
                ),
            }
            out[task_name] = entry
            print(
                f"[Study A | {task_name}] params={entry['active_params']} "
                f"test={entry['test_accuracy']:.4f} exact={entry['test_exact_match']:.4f} "
                f"ood={entry['ood_accuracy'] if entry['ood_accuracy'] is not None else '-'} "
                f"wall={train_wall_sec:.1f}s",
                flush=True,
            )
    return out


def _run_plastic_condition(
    task_name: str,
    cfg: VERAConfig,
    epochs: int,
    seed: int,
    zero_init_growth: bool,
    ckpt_root: Path,
) -> dict[str, Any]:
    """Run controlled 10-epoch plasticity schedule (epochs 1-4 -> grow -> 5 -> widen -> 6-7 -> prune -> 8-10)."""
    set_seed(seed)
    spec = get_task_spec(task_name, profile=cfg.project.profile)
    loaders = build_task_dataloaders(task_name=task_name, config=cfg, seed=seed, ood=False)
    loss_adapter = TaskLossAdapter()
    evaluator = Evaluator(measure_latency=True, latency_runs=3)

    # Start with 3 minimal nodes (min_nodes=3).
    model = VERAModel(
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
        init_node_types=["low_rank_ffn", "token_conv_mix", "global_ctx_mix"],
        default_rank=cfg.model.graph.default_rank,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=cfg.training.lr * 0.01
    )
    tracker = ContributionTracker(
        ema_decay=0.9, utility_weights=cfg.evolution.utility_weights
    )

    trainer = Trainer(
        model=model,
        task_spec=spec,
        config=cfg,
        train_config=TrainConfig.from_vera_config(
            cfg,
            epochs=epochs,
            seed=seed,
            save_checkpoints=False,
            save_json_logs=False,
        ),
        optimizer=optimizer,
        scheduler=scheduler,
        loss_adapter=loss_adapter,
        evaluator=Evaluator(loss_adapter=loss_adapter, measure_latency=False),
    )

    params_trajectory: list[dict[str, Any]] = [
        {"epoch": 0, "nodes": len(model.graph.nodes), "active_params": count_active_params(model)}
    ]
    val_loss_history: list[float] = []
    mutation_events: list[dict[str, Any]] = []
    node_utilities_snapshot: dict[str, Any] = {}

    t_start = time.perf_counter()

    def _run_epochs(ep_start: int, ep_end: int) -> None:
        for ep in range(ep_start, ep_end + 1):
            trainer.current_epoch = ep - 1
            trainer.train_epoch(loaders["train"])
            if trainer.scheduler is not None:
                trainer.scheduler.step()
            for node in model.graph.nodes.values():
                node.age += 1
            v_loss = _eval_val_loss(model, loaders["val"], loss_adapter)
            val_loss_history.append(v_loss)
            params_trajectory.append(
                {
                    "epoch": ep,
                    "nodes": len(model.graph.nodes),
                    "active_params": count_active_params(model),
                }
            )

    def _refresh_optimizer() -> None:
        nonlocal optimizer, scheduler
        cur_lr = float(optimizer.param_groups[0]["lr"])
        old_map = {id(p): name for name, p in model.named_parameters()}
        # Re-read old_map from current optimizer params before rebuilding!
        optimizer = _rebuild_adamw_preserving_state(
            model, optimizer, old_map, lr=cur_lr, weight_decay=cfg.training.weight_decay
        )
        remaining_ep = max(1, epochs - len(val_loss_history))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=remaining_ep, eta_min=cfg.training.lr * 0.01
        )
        trainer.optimizer = optimizer
        trainer.scheduler = scheduler

    # Phase 1: Epochs 1-4
    _run_epochs(1, 4)

    # Mutation 1 at end of Epoch 4: ADD_NODE (GLU_MLP, rank=16)
    val_before_add = _eval_val_loss(model, loaders["val"], loss_adapter)
    old_param_map = {id(p): name for name, p in model.named_parameters()}
    add_rec = StructuralPlasticity.add_node_zero_init(
        model.graph,
        src_id=INPUT_NODE,
        dst_id=OUTPUT_NODE,
        node_type=NodeType.GLU_MLP,
        rank=16,
        max_nodes=cfg.model.graph.max_nodes,
        max_params=cfg.model.budget.max_params,
        current_total_params=count_active_params(model),
    )
    new_nid = add_rec.details["new_node_id"]
    if not zero_init_growth:
        # Control: replace zero-init output weights with standard Kaiming random init.
        out_lin = model.graph.nodes[new_nid]._output_linear()  # type: ignore[operator]
        with torch.no_grad():
            nn.init.kaiming_uniform_(out_lin.weight, a=math.sqrt(5))
            if out_lin.bias is not None:
                out_lin.bias.zero_()

    val_after_add = _eval_val_loss(model, loaders["val"], loss_adapter)
    delta_add = val_after_add - val_before_add
    cur_lr = float(optimizer.param_groups[0]["lr"])
    optimizer = _rebuild_adamw_preserving_state(
        model, optimizer, old_param_map, lr=cur_lr, weight_decay=cfg.training.weight_decay
    )
    trainer.optimizer = optimizer
    mutation_events.append(
        {
            "epoch": 4,
            "operator": "add_node" if zero_init_growth else "add_node_random_init",
            "val_loss_before": val_before_add,
            "val_loss_after": val_after_add,
            "delta_val_loss": delta_add,
            "params_after": count_active_params(model),
            "details": add_rec.details,
        }
    )

    # Epoch 5
    _run_epochs(5, 5)

    # Mutation 2 at end of Epoch 5: WIDEN_NODE ("n0", delta_r=8)
    val_before_widen = _eval_val_loss(model, loaders["val"], loss_adapter)
    old_param_map = {id(p): name for name, p in model.named_parameters()}
    widen_rec = StructuralPlasticity.widen_node_net2net(
        model.graph,
        node_id="n0",
        delta_r=cfg.evolution.rank_step,
        max_rank=cfg.model.graph.max_rank,
        max_params=cfg.model.budget.max_params,
        current_total_params=count_active_params(model),
        noise_std=0.0,
    )
    val_after_widen = _eval_val_loss(model, loaders["val"], loss_adapter)
    delta_widen = val_after_widen - val_before_widen
    cur_lr = float(optimizer.param_groups[0]["lr"])
    optimizer = _rebuild_adamw_preserving_state(
        model, optimizer, old_param_map, lr=cur_lr, weight_decay=cfg.training.weight_decay
    )
    trainer.optimizer = optimizer
    mutation_events.append(
        {
            "epoch": 5,
            "operator": "widen_node",
            "val_loss_before": val_before_widen,
            "val_loss_after": val_after_widen,
            "delta_val_loss": delta_widen,
            "params_after": count_active_params(model),
            "details": widen_rec.details,
        }
    )

    # Epochs 6-7
    _run_epochs(6, 7)

    # ContributionTracker + Prune at end of Epoch 7
    model.train()
    probe_batch = next(iter(loaders["train"]))
    optimizer.zero_grad(set_to_none=True)
    probe_out = model(probe_batch, record_hooks=True)
    probe_loss = loss_adapter.compute_loss(probe_out.logits, probe_batch)
    probe_loss.backward()
    tracker.step_ema(model.graph, mask=probe_batch.attention_mask, loss_computed=True)
    optimizer.zero_grad(set_to_none=True)

    utilities = tracker.compute_utility_scores(
        model.graph,
        val_ablation_fn=lambda nid: _eval_val_loss(
            model, loaders["val"], loss_adapter, ablate_node_id=nid, max_batches=4
        ),
    )
    node_utilities_snapshot = {nid: nm.to_dict() for nid, nm in utilities.items()}

    val_before_prune = _eval_val_loss(model, loaders["val"], loss_adapter)
    old_param_map = {id(p): name for name, p in model.named_parameters()}
    prunable_nodes = StructuralPlasticity.select_prunable_nodes(
        model.graph,
        tracker,
        min_nodes=cfg.model.graph.min_nodes,
        grace_period=cfg.evolution.grace_period_cycles,
        utility_threshold=cfg.evolution.prune_utility_threshold,
        dormant_energy_threshold=cfg.evolution.dormant_energy_threshold,
    )

    prune_op_used = "none"
    prune_details: dict[str, Any] = {}
    if prunable_nodes:
        target_nid = prunable_nodes[0]
        prune_rec = StructuralPlasticity.prune_node(
            model.graph,
            target_nid,
            min_nodes=cfg.model.graph.min_nodes,
            grace_period=cfg.evolution.grace_period_cycles,
            current_total_params=count_active_params(model),
        )
        prune_op_used = "prune_node"
        prune_details = prune_rec.details
    else:
        # Prune lowest-saliency non-bridge edge if no node qualified as dead.
        edge_candidates = sorted(
            tracker.edge_metrics.values(), key=lambda em: (em.weight_abs, em.grad_saliency)
        )
        for em in edge_candidates:
            try:
                prune_rec = StructuralPlasticity.prune_edge(
                    model.graph,
                    em.src,
                    em.dst,
                    require_non_orphan=True,
                    current_total_params=count_active_params(model),
                )
                prune_op_used = "prune_edge"
                prune_details = prune_rec.details
                break
            except ValueError:
                continue

    val_after_prune = _eval_val_loss(model, loaders["val"], loss_adapter)
    delta_prune = val_after_prune - val_before_prune
    cur_lr = float(optimizer.param_groups[0]["lr"])
    optimizer = _rebuild_adamw_preserving_state(
        model, optimizer, old_param_map, lr=cur_lr, weight_decay=cfg.training.weight_decay
    )
    trainer.optimizer = optimizer
    mutation_events.append(
        {
            "epoch": 7,
            "operator": prune_op_used,
            "val_loss_before": val_before_prune,
            "val_loss_after": val_after_prune,
            "delta_val_loss": delta_prune,
            "params_after": count_active_params(model),
            "details": prune_details,
        }
    )

    # Epochs 8-10
    _run_epochs(8, epochs)
    wall_sec = time.perf_counter() - t_start

    cond_label = "vera_plastic" if zero_init_growth else "random_init_growth_ctrl"
    ckpt_path = ckpt_root / f"{task_name}_{cond_label}_final.pt"
    save_checkpoint(
        path=ckpt_path,
        model=model,
        config=cfg,
        task_spec=spec,
        optimizer=optimizer,
        epoch=epochs,
        best_val_loss=min(val_loss_history),
        best_val_metric=0.0,
        evolution_history=mutation_events,
    )

    test_rep = evaluator.evaluate(model, loaders["test"], spec, split="test")
    val_rep = evaluator.evaluate(model, loaders["val"], spec, split="val")

    return {
        "condition": cond_label,
        "checkpoint_path": str(ckpt_path.as_posix()),
        "final_topology": model.serialize_topology(),
        "final_active_params": int(test_rep.active_params),
        "val_loss": float(val_rep.loss),
        "val_accuracy": float(val_rep.primary_metric),
        "test_loss": float(test_rep.loss),
        "test_accuracy": float(test_rep.primary_metric),
        "test_exact_match": float(test_rep.exact_match),
        "delta_val_loss_add": float(delta_add),
        "delta_val_loss_widen": float(delta_widen),
        "delta_val_loss_prune": float(delta_prune),
        "prune_operator": prune_op_used,
        "mutation_events": mutation_events,
        "node_utilities_epoch7": node_utilities_snapshot,
        "params_trajectory": params_trajectory,
        "val_loss_history": val_loss_history,
        "train_wall_sec": float(wall_sec),
        "rss_mb": float(max(test_rep.peak_rss_mb, get_rss_mb())),
    }


def run_study_b(
    cfg: VERAConfig,
    tasks: tuple[str, ...],
    epochs: int,
    seed: int,
    ckpt_root: Path,
) -> dict[str, Any]:
    """Study B: Structural plasticity & knowledge preservation vs random-init growth control."""
    out: dict[str, Any] = {}
    for task_name in tasks:
        plastic = _run_plastic_condition(
            task_name=task_name,
            cfg=cfg,
            epochs=epochs,
            seed=seed,
            zero_init_growth=True,
            ckpt_root=ckpt_root,
        )
        ctrl = _run_plastic_condition(
            task_name=task_name,
            cfg=cfg,
            epochs=epochs,
            seed=seed,
            zero_init_growth=False,
            ckpt_root=ckpt_root,
        )
        out[task_name] = {
            "vera_plastic": plastic,
            "random_init_growth_ctrl": ctrl,
        }
        print(
            f"[Study B | {task_name}] "
            f"plastic_test={plastic['test_accuracy']:.4f} (dL_add={plastic['delta_val_loss_add']:+.6f}, "
            f"dL_widen={plastic['delta_val_loss_widen']:+.6f}, dL_prune={plastic['delta_val_loss_prune']:+.6f}) | "
            f"ctrl_test={ctrl['test_accuracy']:.4f} (dL_add={ctrl['delta_val_loss_add']:+.6f})",
            flush=True,
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VERA v0.2.0 Phase 2 evaluation & plasticity suite.")
    parser.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-a-tasks", nargs="+", default=list(ALL_TASKS))
    parser.add_argument("--study-b-tasks", nargs="+", default=list(STUDY_B_TASKS))
    parser.add_argument("--skip-study-a", action="store_true")
    parser.add_argument("--skip-study-b", action="store_true")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints/v0.2.0")
    parser.add_argument(
        "--output-json", type=str, default="results/v0.2.0/plasticity_summary.json"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.training.epochs = int(args.epochs)
    cfg.training.batch_size = int(args.batch_size)
    cfg.project.seed = int(args.seed)

    configure_cpu_threads(4, 1)
    torch.set_num_threads(4)

    ckpt_root = Path(args.checkpoints_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    v1_ref = _load_v1_reference()
    t0 = time.perf_counter()

    study_a = (
        {}
        if args.skip_study_a
        else run_study_a(
            cfg=cfg,
            tasks=tuple(args.study_a_tasks),
            epochs=int(args.epochs),
            seed=int(args.seed),
            ckpt_root=ckpt_root,
            v1_ref=v1_ref,
        )
    )
    study_b = (
        {}
        if args.skip_study_b
        else run_study_b(
            cfg=cfg,
            tasks=tuple(args.study_b_tasks),
            epochs=int(args.epochs),
            seed=int(args.seed),
            ckpt_root=ckpt_root,
        )
    )

    total_wall_sec = time.perf_counter() - t0
    summary = {
        "metadata": {
            "vera_version": vera.__version__,
            "config_path": str(args.config),
            "profile": cfg.project.profile,
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(cfg.training.lr),
            "weight_decay": float(cfg.training.weight_decay),
            "t_steps": int(cfg.computation.t_max),
            "num_threads": 4,
            "command": " ".join(sys.argv),
            "total_wall_sec": float(total_wall_sec),
        },
        "study_a": study_a,
        "study_b": study_b,
    }

    _assert_no_nans(summary)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 summary to {out_path} in {total_wall_sec:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
