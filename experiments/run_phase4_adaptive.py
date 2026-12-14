"""Run Phase 4 (v0.4.0) Adaptive Computation & Self-Evolution suite on CPU."""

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

import vera
from vera.computation.halting import HaltingMode
from vera.data.tasks import TASK_REGISTRY, build_task_dataloaders, get_task_spec
from vera.evaluation.evaluator import Evaluator
from vera.evolution.controller import SelfEvolutionController
from vera.evolution.metrics import ContributionTracker
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import VERAConfig, load_config
from vera.utils.profiling import configure_cpu_threads, count_active_params, get_rss_mb
from vera.utils.seed import set_seed

PHASE4_TASKS: tuple[str, ...] = (
    "parity_cumulative",
    "balanced_parens",
    "ood_length_gen",
    "grid_symbolic",
)

OOD_TASKS: set[str] = {"parity_cumulative", "ood_length_gen"}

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


def _build_minimal_vera(
    spec: Any,
    cfg: VERAConfig,
    halting_mode: HaltingMode,
) -> VERAModel:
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
        halting_mode=halting_mode,
        t_min=cfg.computation.t_min,
        eps_state=cfg.computation.eps_state,
        eps_out=cfg.computation.eps_out,
        patience=cfg.computation.patience,
        ponder_cdf_threshold=cfg.computation.ponder_cdf_threshold,
        confidence_threshold=cfg.computation.confidence_threshold,
    )


def _measure_length_split_steps(
    model: VERAModel,
    dataloader: Any,
    halting_mode: HaltingMode,
    t_max_override: int | None = None,
) -> dict[str, Any]:
    """Compare mean halting steps on shorter/easier vs longer/harder samples in `dataloader`."""
    was_training = model.training
    model.eval()
    all_lengths: list[torch.Tensor] = []
    all_steps: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in dataloader:
            out = model(batch, halting_mode=halting_mode, t_max_override=t_max_override)
            all_lengths.append(batch.lengths.detach().cpu().to(torch.int64))
            all_steps.append(out.steps_taken.detach().cpu().to(torch.float32))
    if was_training:
        model.train()

    lengths = torch.cat(all_lengths)
    steps = torch.cat(all_steps)
    med = float(lengths.float().median().item())
    short_mask = lengths <= med
    long_mask = lengths > med
    if not long_mask.any():
        return {
            "median_length": med,
            "short_mean_steps": float(steps.mean().item()),
            "long_mean_steps": float(steps.mean().item()),
            "short_count": int(steps.numel()),
            "long_count": 0,
        }
    return {
        "median_length": med,
        "short_mean_steps": float(steps[short_mask].mean().item()),
        "long_mean_steps": float(steps[long_mask].mean().item()),
        "short_count": int(short_mask.sum().item()),
        "long_count": int(long_mask.sum().item()),
    }


def _train_and_eval_condition(
    task_name: str,
    condition_name: str,
    train_mode: HaltingMode,
    cfg: VERAConfig,
    loaders: dict[str, Any],
    spec: Any,
    ckpt_root: Path,
    tmp_dir: str,
    evaluator: Evaluator,
) -> dict[str, Any]:
    set_seed(cfg.project.seed)
    model = _build_minimal_vera(spec, cfg, halting_mode=train_mode)
    init_params = count_active_params(model)
    init_nodes = len(model.graph.nodes)
    init_edges = len(model.graph.edge_weights)

    tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
    controller = SelfEvolutionController(config=cfg)

    run_name = f"{task_name}_{condition_name}"
    train_cfg = TrainConfig.from_vera_config(
        cfg,
        epochs=cfg.training.epochs,
        seed=cfg.project.seed,
        num_threads=4,
        interop_threads=1,
        checkpoints_dir=tmp_dir,
        experiments_dir=tmp_dir,
        run_name=run_name,
        save_checkpoints=True,
        save_json_logs=False,
        measure_eval_latency=False,
        eval_halting_mode=train_mode.value,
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
    metrics = trainer.fit(loaders["train"], loaders["val"], epochs=cfg.training.epochs)
    wall_sec = time.perf_counter() - t0

    best_src = Path(metrics.best_checkpoint_path or "")
    best_dst = ckpt_root / f"{task_name}_{condition_name}_best.pt"
    shutil.copy2(best_src, best_dst)

    loaded = load_checkpoint(best_dst, restore_rng=False)
    best_model: VERAModel = loaded["model"]

    evo_hist = list(metrics.evolution_history)
    accepted_cnt = sum(1 for ev in evo_hist if ev.get("accepted"))
    rejected_cnt = sum(1 for ev in evo_hist if not ev.get("accepted"))
    add_node_accepted = any(
        ev.get("accepted") and ev.get("operator") == "add_node" for ev in evo_hist
    )
    add_node_proposed = any(ev.get("operator") == "add_node" for ev in evo_hist)

    modes_to_eval = (
        [HaltingMode.FIXED]
        if train_mode == HaltingMode.FIXED
        else [HaltingMode.FIXED, HaltingMode.CONVERGENCE, HaltingMode.PONDER, HaltingMode.HYBRID]
    )

    test_by_mode: dict[str, Any] = {}
    ood_by_mode: dict[str, Any] = {}
    length_split_by_mode: dict[str, Any] = {}

    for mode in modes_to_eval:
        rep = evaluator.evaluate(
            best_model, loaders["test"], spec, split="test", halting_mode=mode
        )
        rep_d = rep.to_dict()
        rep_d["steps_histogram"] = {str(k): v for k, v in rep.steps_histogram.items()}
        test_by_mode[mode.value] = rep_d

        if mode != HaltingMode.FIXED:
            length_split_by_mode[mode.value] = _measure_length_split_steps(
                best_model, loaders["test"], halting_mode=mode
            )

        if task_name in OOD_TASKS and "ood_test" in loaders:
            ood_rep = evaluator.evaluate(
                best_model,
                loaders["ood_test"],
                spec,
                split="ood_test",
                t_max_override=cfg.computation.ood_t_max,
                halting_mode=mode,
            )
            ood_d = ood_rep.to_dict()
            ood_d["steps_histogram"] = {str(k): v for k, v in ood_rep.steps_histogram.items()}
            ood_by_mode[mode.value] = ood_d

    default_rep = test_by_mode[train_mode.value]
    return {
        "condition": condition_name,
        "train_halting_mode": train_mode.value,
        "checkpoint_path": str(best_dst.as_posix()),
        "best_epoch": int(metrics.best_epoch),
        "init_params": int(init_params),
        "best_params": int(default_rep["active_params"]),
        "final_params": int(count_active_params(model)),
        "init_nodes": int(init_nodes),
        "final_nodes": int(len(model.graph.nodes)),
        "init_edges": int(init_edges),
        "final_edges": int(len(model.graph.edge_weights)),
        "evolution_cycles": len(evo_hist),
        "accepted_mutations": int(accepted_cnt),
        "rejected_mutations": int(rejected_cnt),
        "add_node_proposed": bool(add_node_proposed),
        "add_node_accepted": bool(add_node_accepted),
        "evolution_history": evo_hist,
        "test_by_mode": test_by_mode,
        "ood_by_mode": ood_by_mode,
        "length_split_by_mode": length_split_by_mode,
        "train_wall_sec": float(wall_sec),
        "rss_mb": float(max(metrics.peak_rss_mb, default_rep["peak_rss_mb"], get_rss_mb())),
    }


def run_suite(
    config_path: str | Path = "configs/cpu_small.yaml",
    tasks: tuple[str, ...] = PHASE4_TASKS,
    epochs: int = 12,
    batch_size: int = 64,
    seed: int = 42,
    warmup_epochs: int = 3,
    interval_epochs: int = 3,
    trial_steps: int = 15,
    num_candidates: int = 3,
    checkpoints_dir: str | Path = "checkpoints/v0.4.0",
    output_json: str | Path = "results/v0.4.0/adaptive_summary.json",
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

    with tempfile.TemporaryDirectory(prefix="vera_p4_") as tmp_dir:
        for task_name in tasks:
            if task_name not in TASK_REGISTRY:
                raise ValueError(f"Unknown task: {task_name}")
            task_t0 = time.perf_counter()
            is_ood = task_name in OOD_TASKS
            spec = get_task_spec(task_name, profile=cfg.project.profile)
            loaders = build_task_dataloaders(
                task_name=task_name, config=cfg, seed=seed, ood=is_ood
            )

            fixed_res = _train_and_eval_condition(
                task_name=task_name,
                condition_name="vera_fixed_t6",
                train_mode=HaltingMode.FIXED,
                cfg=cfg,
                loaders=loaders,
                spec=spec,
                ckpt_root=ckpt_root,
                tmp_dir=tmp_dir,
                evaluator=evaluator,
            )
            adap_res = _train_and_eval_condition(
                task_name=task_name,
                condition_name="vera_adaptive_evolve",
                train_mode=HaltingMode.HYBRID,
                cfg=cfg,
                loaders=loaders,
                spec=spec,
                ckpt_root=ckpt_root,
                tmp_dir=tmp_dir,
                evaluator=evaluator,
            )

            tasks_out[task_name] = {
                "task_spec": spec.to_dict(),
                "task_wall_sec": float(time.perf_counter() - task_t0),
                "vera_fixed_t6": fixed_res,
                "vera_adaptive_evolve": adap_res,
            }

            f_rep = fixed_res["test_by_mode"]["fixed"]
            h_rep = adap_res["test_by_mode"]["hybrid"]
            c_rep = adap_res["test_by_mode"]["convergence"]
            p_rep = adap_res["test_by_mode"]["ponder"]
            print(
                f"[{task_name}] fixed={f_rep['primary_metric']:.4f} (T=6.00) | "
                f"adaptive: fixed={adap_res['test_by_mode']['fixed']['primary_metric']:.4f} "
                f"conv={c_rep['primary_metric']:.4f} (T={c_rep['mean_steps']:.2f}, sav={c_rep['compute_savings_vs_tmax']*100:.1f}%) "
                f"ponder={p_rep['primary_metric']:.4f} (T={p_rep['mean_steps']:.2f}) "
                f"hybrid={h_rep['primary_metric']:.4f} (T={h_rep['mean_steps']:.2f}, sav={h_rep['compute_savings_vs_tmax']*100:.1f}%) "
                f"add_node_acc={adap_res['add_node_accepted']}",
                flush=True,
            )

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
            "t_min": int(cfg.computation.t_min),
            "t_max": int(cfg.computation.t_max),
            "ood_t_max": int(cfg.computation.ood_t_max),
            "ponder_prior_lambda": float(cfg.computation.ponder_prior_lambda),
            "ponder_beta": float(cfg.computation.ponder_beta),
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
    print(f"\nSaved Phase 4 adaptive summary to {out_path} in {total_wall:.1f}s", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VERA v0.4.0 Phase 4 adaptive compute suite.")
    parser.add_argument("--config", type=str, default="configs/cpu_small.yaml")
    parser.add_argument("--tasks", nargs="+", default=list(PHASE4_TASKS))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--interval-epochs", type=int, default=3)
    parser.add_argument("--trial-steps", type=int, default=15)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints/v0.4.0")
    parser.add_argument(
        "--output-json", type=str, default="results/v0.4.0/adaptive_summary.json"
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
