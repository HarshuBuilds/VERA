"""V2.0.10 G6 (grid_symbolic) Recovery Runner.

Phase 1 (inner-loop hypothesis matrix on hparam_val, seed=42, zero test peeking):
  - h1_attn_conv_bidir: [attn_mix, token_conv_mix, causal_bidir], N=2000, ep=25, lr=0.003, t_max=8
  - h2_attn_attn_conv:  [attn_mix, attn_mix, token_conv_mix],     N=2000, ep=25, lr=0.003, t_max=8
  - h3_attn_gctx_gru:   [attn_mix, global_ctx_mix, causal_gru],     N=3000, ep=25, lr=0.003, t_max=8

Phase 2 (5-seed confirmation on the hparam_val winner):
  - Seeds: [42, 123, 456, 789, 2026]
  - Measures 4x4 final_test and 6x6 ood_test exact_grid_match + cell_accuracy,
    mean +/- std, 95% CI (Student-t, df=4), active_params, wall_s, peak_rss_mb.

Strict budgets:
  - <= 100,000 active params
  - <= 1,024 MB RSS
  - CUDA=False (CPU), dtype=float32

Outputs:
  - results/v2/v2.0.10/g6_recovery.json
  - results/v2/v2.0.10/g6_recovery.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation.benchmarks import _apply_overrides, _get_git_sha
from vera.evaluation.evaluator import Evaluator
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import load_config
from vera.utils.profiling import (
    configure_cpu_threads,
    count_active_params,
    count_total_params,
    get_rss_mb,
)
from vera.utils.seed import set_seed

SEEDS: tuple[int, ...] = (42, 123, 456, 789, 2026)
T_CRIT_95_DF4: float = 2.7764451051977987
TASK_NAME: str = "grid_symbolic"
TARGET_4X4_EM: float = 0.25
TARGET_6X6_EM: float = 0.25
MAX_ACTIVE_PARAMS: int = 100_000
MAX_RSS_MB: float = 1024.0

HYPOTHESES: list[dict[str, Any]] = [
    {
        "id": "h1_attn_conv_bidir",
        "init_node_types": ["attn_mix", "token_conv_mix", "causal_bidir"],
        "train_samples": 2000,
        "epochs": 25,
        "lr": 0.003,
        "t_min": 2,
        "t_max": 8,
        "eps_state": 0.14,
        "batch_size": 32,
    },
    {
        "id": "h2_attn_attn_conv",
        "init_node_types": ["attn_mix", "attn_mix", "token_conv_mix"],
        "train_samples": 2000,
        "epochs": 25,
        "lr": 0.003,
        "t_min": 2,
        "t_max": 8,
        "eps_state": 0.14,
        "batch_size": 32,
    },
    {
        "id": "h3_attn_gctx_gru",
        "init_node_types": ["attn_mix", "global_ctx_mix", "causal_gru"],
        "train_samples": 3000,
        "epochs": 25,
        "lr": 0.003,
        "t_min": 2,
        "t_max": 8,
        "eps_state": 0.14,
        "batch_size": 32,
    },
]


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


def _stats(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "std": 0.0,
            "ci95_half": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "per_seed": [],
        }
    mean = sum(values) / n
    if n == 1:
        std = 0.0
        half = 0.0
    else:
        var = sum((x - mean) ** 2 for x in values) / (n - 1)
        std = math.sqrt(var)
        half = T_CRIT_95_DF4 * std / math.sqrt(n)
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95_half": round(half, 6),
        "ci95_low": round(mean - half, 6),
        "ci95_high": round(mean + half, 6),
        "per_seed": [round(float(v), 6) for v in values],
    }


def _extract_cell_acc(report: Any) -> float:
    metrics = getattr(report, "metrics", {}) or {}
    for key in ("cell_accuracy", "token_accuracy", "token_acc", "accuracy"):
        if key in metrics and isinstance(metrics[key], (int, float)):
            return float(metrics[key])
    return float(report.primary_metric)


def _extract_exact_grid(report: Any) -> float:
    metrics = getattr(report, "metrics", {}) or {}
    for key in ("exact_grid_match", "exact_match"):
        if key in metrics and isinstance(metrics[key], (int, float)):
            return float(metrics[key])
    return float(report.primary_metric)


def _run_once(
    *,
    base_cfg_path: Path,
    hyp: dict[str, Any],
    seed: int,
    val_samples: int,
    eval_test_splits: bool,
) -> dict[str, Any]:
    set_seed(seed)
    init_node_types = list(hyp["init_node_types"])

    cfg = load_config(base_cfg_path)
    cfg = _apply_overrides(
        cfg,
        seed=seed,
        epochs=int(hyp["epochs"]),
        batch_size=int(hyp["batch_size"]),
        sample_overrides={
            "train": int(hyp["train_samples"]),
            "val": val_samples,
            "evo_val": val_samples,
            "hparam_val": val_samples,
            "test": val_samples,
            "final_test": val_samples,
            "ood_test": val_samples,
        },
    )
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float32"
    cfg.training.lr = float(hyp["lr"])
    cfg.data.five_split = True
    cfg.data.v2_mode = True
    cfg.model.graph.init_nodes = len(init_node_types)
    cfg.model.graph.min_nodes = min(3, len(init_node_types))
    cfg.model.graph.max_nodes = max(10, len(init_node_types))
    cfg.model.graph.init_node_types = list(init_node_types)
    for nt in init_node_types:
        if nt not in cfg.model.graph.allowed_node_types:
            cfg.model.graph.allowed_node_types.append(nt)
    cfg.computation.halting_mode = "hybrid"
    cfg.computation.t_min = int(hyp["t_min"])
    cfg.computation.t_max = int(hyp["t_max"])
    cfg.computation.eps_state = float(hyp["eps_state"])
    cfg.computation.multistep_supervision = True
    cfg.computation.multistep_weight = 0.25
    cfg.evolution.enabled = False

    spec = get_task_spec(TASK_NAME, profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        TASK_NAME,
        cfg,
        seed=seed,
        ood=True,
        five_split=True,
        v2_mode=True,
    )

    model = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    active_params = int(count_active_params(model))
    total_params = int(count_total_params(model))

    if active_params > MAX_ACTIVE_PARAMS:
        raise ValueError(
            f"Active params {active_params} exceeds budget {MAX_ACTIVE_PARAMS} for {hyp['id']}"
        )

    t0 = time.perf_counter()
    rss_start = float(get_rss_mb())
    with tempfile.TemporaryDirectory(prefix=f"vera_v210_g6_{hyp['id']}_s{seed}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            cfg,
            epochs=int(hyp["epochs"]),
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"v210_g6_{hyp['id']}_s{seed}",
            save_checkpoints=True,
            save_json_logs=False,
            measure_eval_latency=False,
            eval_halting_mode="hybrid",
        )
        trainer = Trainer(
            model=model,
            task_spec=spec,
            config=cfg,
            train_config=train_cfg,
        )
        fit_metrics = trainer.fit(
            train_loader=loaders["train"],
            val_loader=loaders["hparam_val"],
            evo_val_loader=loaders["evo_val"],
            epochs=int(hyp["epochs"]),
        )
        ckpt = getattr(fit_metrics, "best_checkpoint_path", None)
        if ckpt and Path(ckpt).is_file():
            load_checkpoint(ckpt, model=model, restore_rng=False, map_location=trainer.device)

    wall_s = time.perf_counter() - t0
    peak_rss_mb = max(rss_start, float(get_rss_mb()))

    evaluator = Evaluator(measure_latency=False)
    hparam_res = evaluator.evaluate(
        model=model,
        dataloader=loaders["hparam_val"],
        task_spec=spec,
        halting_mode="hybrid",
    )

    out: dict[str, Any] = {
        "hyp_id": hyp["id"],
        "init_node_types": init_node_types,
        "train_samples": int(hyp["train_samples"]),
        "epochs": int(hyp["epochs"]),
        "lr": float(hyp["lr"]),
        "t_min": int(hyp["t_min"]),
        "t_max": int(hyp["t_max"]),
        "seed": int(seed),
        "active_params": active_params,
        "total_params": total_params,
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "hparam_val_exact_grid": round(_extract_exact_grid(hparam_res), 6),
        "hparam_val_cell_acc": round(_extract_cell_acc(hparam_res), 6),
    }

    if eval_test_splits:
        final_res = evaluator.evaluate(
            model=model,
            dataloader=loaders["final_test"],
            task_spec=spec,
            halting_mode="hybrid",
        )
        ood_t_max = max(int(cfg.computation.ood_t_max), int(hyp["t_max"]))
        ood_res = evaluator.evaluate(
            model=model,
            dataloader=loaders["ood_test"],
            task_spec=spec,
            halting_mode="hybrid",
            t_max_override=ood_t_max,
        )
        out["final_test_4x4_exact_grid"] = round(_extract_exact_grid(final_res), 6)
        out["final_test_4x4_cell_acc"] = round(_extract_cell_acc(final_res), 6)
        out["ood_test_6x6_exact_grid"] = round(_extract_exact_grid(ood_res), 6)
        out["ood_test_6x6_cell_acc"] = round(_extract_cell_acc(ood_res), 6)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0.10 G6 grid_symbolic recovery runner")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/v2/default.yaml"),
        help="Path to base V2 config YAML",
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=200,
        help="Number of samples per validation/test split",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/v2/v2.0.10/g6_recovery.json"),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/v2/v2.0.10/g6_recovery.csv"),
    )
    args = parser.parse_args()

    configure_cpu_threads()
    if torch.cuda.is_available():
        print("[WARN] CUDA detected but running CPU-only float32 as required.")

    print("=== Phase 1: Inner-loop hypothesis matrix on hparam_val (seed=42, zero test peeking) ===")
    hyp_results: list[dict[str, Any]] = []
    for hyp in HYPOTHESES:
        print(f"Running {hyp['id']}: {hyp['init_node_types']} N={hyp['train_samples']} ep={hyp['epochs']} lr={hyp['lr']} t_max={hyp['t_max']}")
        res = _run_once(
            base_cfg_path=args.config,
            hyp=hyp,
            seed=42,
            val_samples=args.val_samples,
            eval_test_splits=False,
        )
        hyp_results.append(res)
        print(
            f"  -> {hyp['id']}: hparam_val_em={res['hparam_val_exact_grid']:.4f}, "
            f"cell_acc={res['hparam_val_cell_acc']:.4f}, "
            f"params={res['active_params']}, wall={res['wall_s']:.1f}s, rss={res['peak_rss_mb']:.1f}MB"
        )

    winner_res = max(
        hyp_results,
        key=lambda r: (r["hparam_val_exact_grid"], r["hparam_val_cell_acc"]),
    )
    winner_hyp = next(h for h in HYPOTHESES if h["id"] == winner_res["hyp_id"])
    print(f"\n=== Winner on hparam_val: {winner_hyp['id']} (em={winner_res['hparam_val_exact_grid']:.4f}) ===")

    print("\n=== Phase 2: Full 5-seed validation [42, 123, 456, 789, 2026] ===")
    seed_results: list[dict[str, Any]] = []
    for seed in SEEDS:
        print(f"Running {winner_hyp['id']} seed={seed}...")
        res = _run_once(
            base_cfg_path=args.config,
            hyp=winner_hyp,
            seed=seed,
            val_samples=args.val_samples,
            eval_test_splits=True,
        )
        seed_results.append(res)
        print(
            f"  -> seed={seed}: hparam={res['hparam_val_exact_grid']:.4f}, "
            f"4x4_em={res['final_test_4x4_exact_grid']:.4f} (cell={res['final_test_4x4_cell_acc']:.4f}), "
            f"6x6_em={res['ood_test_6x6_exact_grid']:.4f} (cell={res['ood_test_6x6_cell_acc']:.4f}), "
            f"wall={res['wall_s']:.1f}s, rss={res['peak_rss_mb']:.1f}MB"
        )

    s_4x4_em = _stats([r["final_test_4x4_exact_grid"] for r in seed_results])
    s_4x4_cell = _stats([r["final_test_4x4_cell_acc"] for r in seed_results])
    s_6x6_em = _stats([r["ood_test_6x6_exact_grid"] for r in seed_results])
    s_6x6_cell = _stats([r["ood_test_6x6_cell_acc"] for r in seed_results])
    s_hparam_em = _stats([r["hparam_val_exact_grid"] for r in seed_results])
    s_wall = _stats([r["wall_s"] for r in seed_results])
    max_rss = max(r["peak_rss_mb"] for r in seed_results)
    active_params = seed_results[0]["active_params"]

    gate_pass = (
        s_4x4_em["mean"] >= TARGET_4X4_EM
        and s_6x6_em["mean"] >= TARGET_6X6_EM
        and active_params <= MAX_ACTIVE_PARAMS
        and max_rss <= MAX_RSS_MB
    )
    status = "PASS" if gate_pass else "NOT MET"

    summary: dict[str, Any] = {
        "experiment": "v2.0.10_g6_recovery",
        "task": TASK_NAME,
        "git_sha": _get_git_sha(),
        "device": "cpu",
        "dtype": "float32",
        "cuda_available": bool(torch.cuda.is_available()),
        "budgets": {
            "max_active_params": MAX_ACTIVE_PARAMS,
            "max_rss_mb": MAX_RSS_MB,
            "target_4x4_exact_grid": TARGET_4X4_EM,
            "target_6x6_exact_grid": TARGET_6X6_EM,
        },
        "phase1_hypotheses_seed42": hyp_results,
        "winner": winner_hyp,
        "phase2_5seed_results": seed_results,
        "aggregate": {
            "hparam_val_exact_grid": s_hparam_em,
            "final_test_4x4_exact_grid": s_4x4_em,
            "final_test_4x4_cell_acc": s_4x4_cell,
            "ood_test_6x6_exact_grid": s_6x6_em,
            "ood_test_6x6_cell_acc": s_6x6_cell,
            "wall_s": s_wall,
            "max_peak_rss_mb": round(max_rss, 2),
            "active_params": active_params,
        },
        "status": status,
    }

    _write_json(summary, args.out_json)

    csv_rows: list[dict[str, Any]] = []
    for r in seed_results:
        csv_rows.append(
            {
                "phase": "5seed",
                "hyp_id": r["hyp_id"],
                "seed": r["seed"],
                "active_params": r["active_params"],
                "wall_s": r["wall_s"],
                "peak_rss_mb": r["peak_rss_mb"],
                "hparam_val_exact_grid": r["hparam_val_exact_grid"],
                "hparam_val_cell_acc": r["hparam_val_cell_acc"],
                "final_test_4x4_exact_grid": r["final_test_4x4_exact_grid"],
                "final_test_4x4_cell_acc": r["final_test_4x4_cell_acc"],
                "ood_test_6x6_exact_grid": r["ood_test_6x6_exact_grid"],
                "ood_test_6x6_cell_acc": r["ood_test_6x6_cell_acc"],
            }
        )
    _write_csv(csv_rows, args.out_csv)

    print(
        f"\n=== FINAL G6 RESULT: {status} | "
        f"4x4_em={s_4x4_em['mean']:.4f}+/-{s_4x4_em['std']:.4f} | "
        f"6x6_em={s_6x6_em['mean']:.4f}+/-{s_6x6_em['std']:.4f} | "
        f"params={active_params} | max_rss={max_rss:.1f}MB ==="
    )


if __name__ == "__main__":
    main()
