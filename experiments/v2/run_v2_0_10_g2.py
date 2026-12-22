"""V2.0.10 G2 (balanced_parens) Recovery Runner.

Phase 1 (autoresearch inner loop, zero test peeking):
  Evaluate 3 drift-free topologies (NO global_ctx_mix, <= 100k active params)
  on hparam_val only at seed=42:
    - [causal_gru, low_rank_ffn, causal_gated] N=2000, ep=25, lr=0.004, t_max=6
    - [causal_gru, causal_gru, low_rank_ffn]   N=2000, ep=25, lr=0.003, t_max=6
    - [causal_gru, attn_mix, low_rank_ffn]     N=2000, ep=25, lr=0.003, t_max=6

Phase 2 (full 5-seed confirmation on the hparam_val winner):
  Run seeds [42, 123, 456, 789, 2026] and report hparam_val, final_test,
  ood_default, ood_test L=64, and ood_test L=128 exact match + token accuracy
  with mean +/- std and 95% Student-t CI (df=4).

Targets (strict, never relaxed):
  - ood_l64_em  >= 0.90
  - ood_l128_em >= 0.80

Outputs:
  - results/v2/v2.0.10/g2_recovery.json
  - results/v2/v2.0.10/g2_recovery.csv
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

TASK_NAME: str = "balanced_parens"
TARGET_L64_EM: float = 0.90
TARGET_L128_EM: float = 0.80
MAX_ACTIVE_PARAMS: int = 100_000

HYPOTHESES: tuple[dict[str, Any], ...] = (
    {
        "name": "h1_gru_ffn_gated",
        "init_node_types": ["causal_gru", "low_rank_ffn", "causal_gated"],
        "train_samples": 2000,
        "epochs": 25,
        "lr": 0.004,
        "t_max": 6,
    },
    {
        "name": "h2_gru_gru_ffn",
        "init_node_types": ["causal_gru", "causal_gru", "low_rank_ffn"],
        "train_samples": 2000,
        "epochs": 25,
        "lr": 0.003,
        "t_max": 6,
    },
    {
        "name": "h3_gru_attn_ffn",
        "init_node_types": ["causal_gru", "attn_mix", "low_rank_ffn"],
        "train_samples": 2000,
        "epochs": 25,
        "lr": 0.003,
        "t_max": 6,
    },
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


def _run_one(
    *,
    base_cfg_path: Path,
    hypothesis_name: str,
    init_node_types: list[str],
    seed: int,
    train_samples: int,
    epochs: int,
    lr: float,
    t_max: int,
    batch_size: int,
    val_samples: int,
    eval_test_and_ood: bool,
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
    cfg.model.graph.init_nodes = len(init_node_types)
    cfg.model.graph.min_nodes = min(3, len(init_node_types))
    cfg.model.graph.max_nodes = max(10, len(init_node_types))
    cfg.model.graph.init_node_types = list(init_node_types)
    for nt in init_node_types:
        if nt not in cfg.model.graph.allowed_node_types:
            cfg.model.graph.allowed_node_types.append(nt)
    cfg.computation.halting_mode = "hybrid"
    cfg.computation.t_min = 2
    cfg.computation.t_max = int(t_max)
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

    if active_params > MAX_ACTIVE_PARAMS:
        return {
            "hypothesis": hypothesis_name,
            "seed": seed,
            "topology": ",".join(init_node_types),
            "train_samples": train_samples,
            "epochs": epochs,
            "lr": lr,
            "t_max": t_max,
            "batch_size": batch_size,
            "active_params": active_params,
            "total_params": total_params,
            "skipped_param_budget": True,
            "wall_s": 0.0,
            "peak_rss_mb": round(float(get_rss_mb()), 2),
            "hparam_val_em": 0.0,
            "hparam_val_tok_acc": 0.0,
            "hparam_val_steps": 0.0,
        }

    t0 = time.perf_counter()
    rss_start = float(get_rss_mb())
    with tempfile.TemporaryDirectory(prefix=f"vera_v210_g2_{hypothesis_name}_s{seed}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            cfg,
            epochs=epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"v210_g2_{hypothesis_name}_s{seed}",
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

    rec: dict[str, Any] = {
        "hypothesis": hypothesis_name,
        "seed": seed,
        "topology": ",".join(init_node_types),
        "train_samples": train_samples,
        "epochs": epochs,
        "lr": lr,
        "t_max": t_max,
        "batch_size": batch_size,
        "active_params": active_params,
        "total_params": total_params,
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "hparam_val_em": round(float(hparam_res.exact_match), 6),
        "hparam_val_tok_acc": round(_extract_token_accuracy(hparam_res), 6),
        "hparam_val_steps": round(float(hparam_res.mean_steps), 4),
    }

    if not eval_test_and_ood:
        return rec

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

    rec.update(
        {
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
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0.10 G2 Recovery Runner")
    parser.add_argument("--config", type=Path, default=Path("configs/v2_cpu_small.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/v2/v2.0.10"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-samples", type=int, default=200)
    args = parser.parse_args()

    configure_cpu_threads(4)
    t_global = time.perf_counter()

    print(
        f"[v2.0.10-g2] Phase 1: hparam_val screen (seed=42, zero test peeking) "
        f"task={TASK_NAME} cuda={torch.cuda.is_available()}"
    )

    screen_results: list[dict[str, Any]] = []
    for h in HYPOTHESES:
        print(
            f"  [screen] {h['name']} topo={','.join(h['init_node_types'])} "
            f"N={h['train_samples']} ep={h['epochs']} lr={h['lr']} t_max={h['t_max']}"
        )
        rec = _run_one(
            base_cfg_path=args.config,
            hypothesis_name=h["name"],
            init_node_types=list(h["init_node_types"]),
            seed=42,
            train_samples=int(h["train_samples"]),
            epochs=int(h["epochs"]),
            lr=float(h["lr"]),
            t_max=int(h["t_max"]),
            batch_size=args.batch_size,
            val_samples=args.val_samples,
            eval_test_and_ood=False,
        )
        screen_results.append(rec)
        print(
            f"    -> hparam_em={rec['hparam_val_em']:.4f} tok={rec['hparam_val_tok_acc']:.4f} "
            f"params={rec['active_params']} wall={rec['wall_s']:.1f}s rss={rec['peak_rss_mb']:.1f}MB"
        )

    valid_screens = [r for r in screen_results if not r.get("skipped_param_budget")]
    if not valid_screens:
        raise RuntimeError("No hypothesis fit within the 100k active_params budget.")

    best_screen = max(
        valid_screens,
        key=lambda r: (float(r["hparam_val_em"]), float(r["hparam_val_tok_acc"])),
    )
    winner = next(h for h in HYPOTHESES if h["name"] == best_screen["hypothesis"])
    print(
        f"[v2.0.10-g2] Winner on hparam_val: {winner['name']} "
        f"(hparam_em={best_screen['hparam_val_em']:.4f}, tok={best_screen['hparam_val_tok_acc']:.4f})"
    )

    print(f"[v2.0.10-g2] Phase 2: 5-seed confirmation for {winner['name']} ...")
    rows: list[dict[str, Any]] = []
    for idx, seed in enumerate(SEEDS, start=1):
        print(f"  [{idx}/{len(SEEDS)}] seed={seed} ...")
        rec = _run_one(
            base_cfg_path=args.config,
            hypothesis_name=winner["name"],
            init_node_types=list(winner["init_node_types"]),
            seed=seed,
            train_samples=int(winner["train_samples"]),
            epochs=int(winner["epochs"]),
            lr=float(winner["lr"]),
            t_max=int(winner["t_max"]),
            batch_size=args.batch_size,
            val_samples=args.val_samples,
            eval_test_and_ood=True,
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
        "schema_version": "2.0.10-g2-recovery",
        "vera_version": "2.0.10",
        "git_sha": _get_git_sha(),
        "gate": "G2",
        "task": TASK_NAME,
        "seeds": list(SEEDS),
        "screen_results": screen_results,
        "winner": {
            "name": winner["name"],
            "init_node_types": list(winner["init_node_types"]),
            "global_ctx_mix": False,
            "train_samples": int(winner["train_samples"]),
            "epochs": int(winner["epochs"]),
            "lr": float(winner["lr"]),
            "t_max": int(winner["t_max"]),
            "batch_size": args.batch_size,
            "val_samples": args.val_samples,
            "halting_mode": "hybrid",
            "t_min": 2,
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

    out_json = args.out_dir / "g2_recovery.json"
    out_csv = args.out_dir / "g2_recovery.csv"
    _write_json(summary, out_json)
    _write_csv(rows, out_csv)
    print(
        f"[v2.0.10-g2] DONE verdict={verdict} winner={winner['name']} "
        f"L64_em={l64_mean:.4f} (target>={TARGET_L64_EM}) "
        f"L128_em={l128_mean:.4f} (target>={TARGET_L128_EM}) "
        f"total_wall={total_wall_s:.1f}s -> {out_json}, {out_csv}"
    )


if __name__ == "__main__":
    main()
