"""V2.0.9 G1 (parity_cumulative) 5-Seed Verification Runner.

Verifies the winning V2.0.8 topology for G1 (parity_cumulative) across all
5 independent seeds [42, 123, 456, 789, 2026]:
  - init_node_types: [causal_gru, low_rank_ffn, causal_gated] (no global_ctx_mix)
  - train_samples: 2000, epochs: 20, lr: 0.004, batch_size: 64
  - device: cpu, dtype: float32, halting_mode: hybrid, evolution: disabled

Evaluates hparam_val, final_test, default ood_test, and explicit ood_test
probes at L=64 and L=128 (exact match + token accuracy).

Outputs:
  - results/v2/v2.0.9/g1_5seed_summary.json
  - results/v2/v2.0.9/g1_5seed_summary.csv

STRICT HONESTY:
  - Deterministic seeding per seed.
  - Model checkpoint selection uses hparam_val only (never final_test/ood_test).
  - Never fabricates, extrapolates, or relaxes any benchmark target.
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
from torch.utils.data import DataLoader

from vera.data.base import collate_task_batch
from vera.data.tasks import build_task_dataloaders, build_task_dataset, get_task_spec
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
T_CRIT_95_DF4: float = 2.7764451051977987  # Two-sided 95% Student-t critical value for df=4 (n=5)

TASK_NAME: str = "parity_cumulative"
INIT_NODE_TYPES: list[str] = ["causal_gru", "low_rank_ffn", "causal_gated"]
TARGET_L64_EM: float = 0.95
TARGET_L128_EM: float = 0.90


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
        t_crit = T_CRIT_95_DF4 if n == 5 else 2.7764451051977987
        half = t_crit * std / math.sqrt(n)
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95_half": round(half, 6),
        "ci95_low": round(mean - half, 6),
        "ci95_high": round(mean + half, 6),
        "per_seed": [round(float(v), 6) for v in values],
    }


def _extract_token_accuracy(report: Any) -> float:
    metrics = getattr(report, "metrics", {}) or {}
    for key in ("token_accuracy", "token_acc", "accuracy"):
        if key in metrics and isinstance(metrics[key], (int, float)):
            return float(metrics[key])
    return float(report.primary_metric)


def _run_seed(
    *,
    base_cfg_path: Path,
    seed: int,
    train_samples: int,
    epochs: int,
    lr: float,
    batch_size: int,
    val_samples: int,
) -> dict[str, Any]:
    set_seed(seed)

    cfg = load_config(base_cfg_path)
    cfg = _apply_overrides(
        cfg,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        sample_overrides={
            "train": train_samples,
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
    cfg.training.lr = float(lr)
    cfg.data.five_split = True
    cfg.data.v2_mode = True
    cfg.model.graph.init_nodes = len(INIT_NODE_TYPES)
    cfg.model.graph.min_nodes = min(3, len(INIT_NODE_TYPES))
    cfg.model.graph.max_nodes = max(10, len(INIT_NODE_TYPES))
    cfg.model.graph.init_node_types = list(INIT_NODE_TYPES)
    for nt in INIT_NODE_TYPES:
        if nt not in cfg.model.graph.allowed_node_types:
            cfg.model.graph.allowed_node_types.append(nt)
    cfg.computation.halting_mode = "hybrid"
    cfg.computation.t_min = 2
    cfg.computation.t_max = 6
    cfg.computation.eps_state = 0.14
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

    t0 = time.perf_counter()
    rss_start = float(get_rss_mb())
    with tempfile.TemporaryDirectory(prefix=f"vera_v209_g1_s{seed}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            cfg,
            epochs=epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"v209_g1_s{seed}",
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
            epochs=epochs,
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
    final_res = evaluator.evaluate(
        model=model,
        dataloader=loaders["final_test"],
        task_spec=spec,
        halting_mode="hybrid",
    )
    ood_t_max = int(cfg.computation.ood_t_max)
    ood_res = evaluator.evaluate(
        model=model,
        dataloader=loaders["ood_test"],
        task_spec=spec,
        halting_mode="hybrid",
        t_max_override=ood_t_max,
    )

    # Explicit length-specific OOD probes at L=64 and L=128
    probes: dict[str, dict[str, float]] = {}
    for idx, length in enumerate((64, 128)):
        ds = build_task_dataset(
            task_name=TASK_NAME,
            split="ood_test",
            num_samples=val_samples,
            seed=seed + 3000 + idx * 37,
            profile=cfg.project.profile,
            v2_mode=True,
            length_override=length,
        )
        p_loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_task_batch,
        )
        rep = evaluator.evaluate(
            model=model,
            dataloader=p_loader,
            task_spec=ds.spec,
            halting_mode="hybrid",
            t_max_override=ood_t_max,
        )
        probes[f"L={length}"] = {
            "exact_match": round(float(rep.exact_match), 6),
            "token_accuracy": round(_extract_token_accuracy(rep), 6),
            "primary_metric": round(float(rep.primary_metric), 6),
            "mean_steps": round(float(rep.mean_steps), 4),
        }

    return {
        "seed": seed,
        "topology": ",".join(INIT_NODE_TYPES),
        "train_samples": train_samples,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "active_params": active_params,
        "total_params": total_params,
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "hparam_val_em": round(float(hparam_res.exact_match), 6),
        "hparam_val_tok_acc": round(_extract_token_accuracy(hparam_res), 6),
        "hparam_val_steps": round(float(hparam_res.mean_steps), 4),
        "final_test_em": round(float(final_res.exact_match), 6),
        "final_test_tok_acc": round(_extract_token_accuracy(final_res), 6),
        "final_test_steps": round(float(final_res.mean_steps), 4),
        "ood_default_em": round(float(ood_res.exact_match), 6),
        "ood_default_tok_acc": round(_extract_token_accuracy(ood_res), 6),
        "ood_default_steps": round(float(ood_res.mean_steps), 4),
        "ood_l64_em": probes["L=64"]["exact_match"],
        "ood_l64_tok_acc": probes["L=64"]["token_accuracy"],
        "ood_l64_steps": probes["L=64"]["mean_steps"],
        "ood_l128_em": probes["L=128"]["exact_match"],
        "ood_l128_tok_acc": probes["L=128"]["token_accuracy"],
        "ood_l128_steps": probes["L=128"]["mean_steps"],
        "status_l64": "PASS" if probes["L=64"]["exact_match"] >= TARGET_L64_EM else "NOT MET",
        "status_l128": "PASS" if probes["L=128"]["exact_match"] >= TARGET_L128_EM else "NOT MET",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0.9 G1 5-Seed Verification")
    parser.add_argument("--config", type=Path, default=Path("configs/v2_cpu_small.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/v2/v2.0.9"))
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.004)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-samples", type=int, default=200)
    args = parser.parse_args()

    configure_cpu_threads(4)

    print(
        f"[v2.0.9-g1] Starting 5-seed verification for {TASK_NAME} "
        f"topo={','.join(INIT_NODE_TYPES)} N={args.train_samples} ep={args.epochs} "
        f"lr={args.lr} bs={args.batch_size} cuda={torch.cuda.is_available()}"
    )

    t_global = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for idx, seed in enumerate(SEEDS, start=1):
        print(f"[{idx}/{len(SEEDS)}] seed={seed} ...")
        rec = _run_seed(
            base_cfg_path=args.config,
            seed=seed,
            train_samples=args.train_samples,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            val_samples=args.val_samples,
        )
        rows.append(rec)
        print(
            f"    -> hparam_em={rec['hparam_val_em']:.4f} final_em={rec['final_test_em']:.4f} "
            f"L64_em={rec['ood_l64_em']:.4f} (tok={rec['ood_l64_tok_acc']:.4f}) "
            f"L128_em={rec['ood_l128_em']:.4f} (tok={rec['ood_l128_tok_acc']:.4f}) "
            f"params={rec['active_params']} wall={rec['wall_s']:.1f}s rss={rec['peak_rss_mb']:.1f}MB"
        )

    total_wall_s = time.perf_counter() - t_global

    stat_keys = [
        "hparam_val_em",
        "hparam_val_tok_acc",
        "final_test_em",
        "final_test_tok_acc",
        "ood_default_em",
        "ood_default_tok_acc",
        "ood_l64_em",
        "ood_l64_tok_acc",
        "ood_l128_em",
        "ood_l128_tok_acc",
        "wall_s",
        "peak_rss_mb",
    ]
    aggregate = {k: _stats([float(r[k]) for r in rows]) for k in stat_keys}

    l64_mean = aggregate["ood_l64_em"]["mean"]
    l128_mean = aggregate["ood_l128_em"]["mean"]
    verdict = "PASS" if (l64_mean >= TARGET_L64_EM and l128_mean >= TARGET_L128_EM) else "NOT MET"

    summary = {
        "schema_version": "2.0.9-g1-5seed",
        "vera_version": "2.0.9",
        "git_sha": _get_git_sha(),
        "gate": "G1",
        "task": TASK_NAME,
        "seeds": list(SEEDS),
        "config": {
            "base_config": str(args.config),
            "init_node_types": list(INIT_NODE_TYPES),
            "global_ctx_mix": False,
            "train_samples": args.train_samples,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "val_samples": args.val_samples,
            "halting_mode": "hybrid",
            "t_min": 2,
            "t_max": 6,
            "eps_state": 0.14,
            "multistep_supervision": True,
            "multistep_weight": 0.25,
            "evolution_enabled": False,
        },
        "environment": {
            "device": "cpu",
            "dtype": "float32",
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
        },
        "targets": {
            "ood_l64_em": TARGET_L64_EM,
            "ood_l128_em": TARGET_L128_EM,
        },
        "active_params": rows[0]["active_params"] if rows else 0,
        "total_params": rows[0]["total_params"] if rows else 0,
        "total_wall_s": round(total_wall_s, 3),
        "verdict": verdict,
        "aggregate": aggregate,
        "runs": rows,
    }

    out_json = args.out_dir / "g1_5seed_summary.json"
    out_csv = args.out_dir / "g1_5seed_summary.csv"
    _write_json(summary, out_json)
    _write_csv(rows, out_csv)
    print(
        f"[v2.0.9-g1] DONE verdict={verdict} "
        f"L64_em={l64_mean:.4f} (target>={TARGET_L64_EM}) "
        f"L128_em={l128_mean:.4f} (target>={TARGET_L128_EM}) "
        f"total_wall={total_wall_s:.1f}s -> {out_json}, {out_csv}"
    )


if __name__ == "__main__":
    main()
