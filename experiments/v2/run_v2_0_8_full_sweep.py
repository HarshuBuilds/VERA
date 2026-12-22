"""V2.0.8 Full Recovery Benchmark Sweep Runner (G1-G6).

Runs the targeted CPU-only recovery sweep across G1-G6 with no artificial
time cutoff, incorporating the new NodeType.ATTN_MIX primitive for
G3 (sorting), G4 (sequence_copy_reverse), and G5 (modular_arithmetic).

Outputs:
  - results/v2/v2.0.8/full_recovery_experiments.json
  - results/v2/v2.0.8/full_recovery_experiments.csv

STRICT HONESTY:
  - Selection decisions use hparam_val only (never final_test/ood_test).
  - Never fabricates, extrapolates, or relaxes any benchmark target.
  - Keeps v2.0.0 unreleased unless ALL 14 gates G1-G14 PASS on 5 seeds.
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

TASK_TO_GATE: dict[str, str] = {
    "parity_cumulative": "G1",
    "balanced_parens": "G2",
    "sorting": "G3",
    "sequence_copy_reverse": "G4",
    "modular_arithmetic": "G5",
    "grid_symbolic": "G6",
}

GATE_THRESHOLDS_OOD: dict[str, float] = {
    "G1": 0.95,  # L=64 >= 0.95 (L=128 >= 0.90)
    "G2": 0.90,  # L=64 >= 0.90 (L=128 >= 0.80)
    "G3": 0.85,  # L=32 >= 0.85 (L=64 >= 0.75)
    "G4": 0.95,  # L=64 >= 0.95 (L=128 >= 0.90)
    "G5": 0.80,  # 5-op >= 0.80 (3-op >= 0.90)
    "G6": 0.25,  # 4x4 & 6x6 exact_grid_match >= 0.25
}

DEFAULT_V207_BASELINES: dict[str, float] = {
    "parity_cumulative": 0.618,
    "balanced_parens": 0.633,
    "sorting": 0.0,
    "sequence_copy_reverse": 0.0,
    "modular_arithmetic": 0.094,
    "grid_symbolic": 0.164,
}


def _load_v207_baselines(release_gate_path: Path) -> dict[str, float]:
    if not release_gate_path.exists():
        return dict(DEFAULT_V207_BASELINES)
    data = json.loads(release_gate_path.read_text(encoding="utf-8"))
    gates = data.get("gates", {})
    out = dict(DEFAULT_V207_BASELINES)
    if "G1" in gates:
        out["parity_cumulative"] = float(gates["G1"]["measured"]["L=64"]["mean"])
    if "G2" in gates:
        out["balanced_parens"] = float(gates["G2"]["measured"]["L=64"]["mean"])
    if "G3" in gates:
        out["sorting"] = float(gates["G3"]["measured"]["L=32"]["mean"])
    if "G4" in gates:
        out["sequence_copy_reverse"] = float(gates["G4"]["measured"]["L=64"]["mean"])
    if "G5" in gates:
        out["modular_arithmetic"] = float(gates["G5"]["measured"]["5-op"]["mean"])
    if "G6" in gates:
        out["grid_symbolic"] = float(gates["G6"]["measured"]["6x6_exact_grid_match"]["mean"])
    return out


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


def _run_single_experiment(
    *,
    base_cfg_path: Path,
    experiment_id: str,
    task: str,
    seed: int,
    train_samples: int,
    epochs: int,
    init_node_types: list[str],
    lr: float = 0.003,
    t_min: int = 2,
    t_max: int = 6,
    eps_state: float = 0.14,
    multistep_supervision: bool = True,
    multistep_weight: float = 0.25,
    curriculum: bool = False,
    replay_ratio: float = 0.20,
    val_samples: int = 200,
    batch_size: int = 32,
    v207_baseline_ood_em: float = 0.0,
) -> dict[str, Any]:
    gate = TASK_TO_GATE[task]
    threshold = GATE_THRESHOLDS_OOD[gate]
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
    cfg.computation.t_min = int(t_min)
    cfg.computation.t_max = int(t_max)
    cfg.computation.eps_state = float(eps_state)
    cfg.computation.multistep_supervision = bool(multistep_supervision)
    cfg.computation.multistep_weight = float(multistep_weight)
    cfg.evolution.enabled = False

    spec = get_task_spec(task, profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        task,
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
    with tempfile.TemporaryDirectory(prefix=f"vera_v208_full_{experiment_id}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            cfg,
            epochs=epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"{experiment_id}_s{seed}",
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
    ood_res = evaluator.evaluate(
        model=model,
        dataloader=loaders["ood_test"],
        task_spec=spec,
        halting_mode="hybrid",
        t_max_override=int(cfg.computation.ood_t_max),
    )

    ood_em = float(ood_res.exact_match)
    status = "PASS" if ood_em >= threshold else "NOT MET"

    return {
        "experiment_id": experiment_id,
        "gate": gate,
        "task": task,
        "seed": seed,
        "topology": ",".join(init_node_types),
        "samples": train_samples,
        "epochs": epochs,
        "lr": lr,
        "t_min": t_min,
        "t_max": t_max,
        "eps_state": eps_state,
        "multistep_supervision": multistep_supervision,
        "curriculum": curriculum,
        "replay_ratio": replay_ratio if curriculum else 0.0,
        "hparam_val_em": round(float(hparam_res.exact_match), 6),
        "hparam_val_pm": round(float(hparam_res.primary_metric), 6),
        "final_test_em": round(float(final_res.exact_match), 6),
        "final_test_pm": round(float(final_res.primary_metric), 6),
        "ood_test_em": round(ood_em, 6),
        "ood_test_pm": round(float(ood_res.primary_metric), 6),
        "mean_steps_id": round(float(final_res.mean_steps), 4),
        "mean_steps_ood": round(float(ood_res.mean_steps), 4),
        "active_params": active_params,
        "total_params": total_params,
        "peak_rss_mb": round(peak_rss_mb, 2),
        "wall_s": round(wall_s, 3),
        "gate_threshold_ood_em": threshold,
        "v207_baseline_ood_em": round(v207_baseline_ood_em, 6),
        "delta_ood_em_vs_v207": round(ood_em - v207_baseline_ood_em, 6),
        "status": status,
    }


def build_sweep_matrix(seed: int = 42, smoke: bool = False) -> list[dict[str, Any]]:
    if smoke:
        return [
            dict(
                experiment_id="smoke_g3_attn_mix",
                task="sorting",
                seed=seed,
                train_samples=160,
                epochs=2,
                lr=0.003,
                t_max=8,
                init_node_types=["attn_mix", "causal_bidir", "glu_mlp"],
            )
        ]

    specs: list[dict[str, Any]] = []

    # G1 (parity_cumulative): Compare causal_gru vs causal_bidir vs causal_gated
    # WITHOUT global_ctx_mix, plus [causal_gru, low_rank_ffn, causal_gated].
    for eid, nodes in [
        ("g1_causal_gru_only", ["causal_gru", "causal_gru", "causal_gru"]),
        ("g1_causal_bidir_only", ["causal_bidir", "causal_bidir", "causal_bidir"]),
        ("g1_causal_gated_only", ["causal_gated", "causal_gated", "causal_gated"]),
        ("g1_gru_ffn_gated", ["causal_gru", "low_rank_ffn", "causal_gated"]),
    ]:
        specs.append(
            dict(
                experiment_id=eid,
                task="parity_cumulative",
                seed=seed,
                train_samples=2000,
                epochs=20,
                lr=0.004,
                init_node_types=nodes,
            )
        )

    # G2 (balanced_parens): 2000 samples, 20 epochs, lr=0.003, shuffled vs curriculum
    for eid, curr in [
        ("g2_shuffled", False),
        ("g2_curriculum", True),
    ]:
        specs.append(
            dict(
                experiment_id=eid,
                task="balanced_parens",
                seed=seed,
                train_samples=2000,
                epochs=20,
                lr=0.003,
                init_node_types=["causal_gru", "low_rank_ffn", "causal_gated"],
                curriculum=curr,
                replay_ratio=0.20,
            )
        )

    # G3 (sorting): attn_mix vs causal_bidir baseline
    for eid, nodes in [
        ("g3_attn_mix", ["attn_mix", "causal_bidir", "glu_mlp"]),
        ("g3_causal_bidir", ["causal_bidir", "causal_bidir", "glu_mlp"]),
    ]:
        specs.append(
            dict(
                experiment_id=eid,
                task="sorting",
                seed=seed,
                train_samples=2000,
                epochs=20,
                lr=0.003,
                t_max=8,
                multistep_supervision=True,
                init_node_types=nodes,
            )
        )

    # G4 (sequence_copy_reverse): attn_mix vs causal_bidir baseline
    for eid, nodes in [
        ("g4_attn_mix", ["attn_mix", "causal_bidir", "glu_mlp"]),
        ("g4_causal_bidir", ["causal_bidir", "causal_bidir", "glu_mlp"]),
    ]:
        specs.append(
            dict(
                experiment_id=eid,
                task="sequence_copy_reverse",
                seed=seed,
                train_samples=2000,
                epochs=20,
                lr=0.003,
                t_max=8,
                init_node_types=nodes,
            )
        )

    # G5 (modular_arithmetic): t_min=4, t_max=8, eps_state=0.05, direct CE vs multistep
    for eid, ms in [
        ("g5_direct_ce", False),
        ("g5_multistep", True),
    ]:
        specs.append(
            dict(
                experiment_id=eid,
                task="modular_arithmetic",
                seed=seed,
                train_samples=2000,
                epochs=20,
                lr=0.003,
                t_min=4,
                t_max=8,
                eps_state=0.05,
                multistep_supervision=ms,
                init_node_types=["causal_bidir", "attn_mix", "glu_mlp"],
            )
        )

    # G6 (grid_symbolic): 2000 samples, 20 epochs, shuffled vs curriculum, t_max=8
    for eid, curr in [
        ("g6_shuffled_t8", False),
        ("g6_curriculum_t8", True),
    ]:
        specs.append(
            dict(
                experiment_id=eid,
                task="grid_symbolic",
                seed=seed,
                train_samples=2000,
                epochs=20,
                lr=0.003,
                t_max=8,
                init_node_types=["token_conv_mix", "global_ctx_mix", "causal_bidir"],
                curriculum=curr,
                replay_ratio=0.20,
            )
        )

    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0.8 Full Recovery Benchmark Sweep (G1-G6)")
    parser.add_argument("--config", type=Path, default=Path("configs/v2_cpu_small.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/v2/v2.0.8"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    configure_cpu_threads(4)
    baselines = _load_v207_baselines(Path("results/v2/release_gate.json"))
    matrix = build_sweep_matrix(seed=args.seed, smoke=args.smoke)

    print(
        f"[v2.0.8-full] Starting {len(matrix)} runs on CPU "
        f"(cuda={torch.cuda.is_available()}, seed={args.seed}, no time cutoff)"
    )

    t_global = time.perf_counter()
    records: list[dict[str, Any]] = []
    for idx, spec in enumerate(matrix, start=1):
        task = spec["task"]
        print(
            f"[{idx}/{len(matrix)}] RUN {spec['experiment_id']} "
            f"task={task} N={spec['train_samples']} ep={spec['epochs']} "
            f"topo={','.join(spec['init_node_types'])} ..."
        )
        rec = _run_single_experiment(
            base_cfg_path=args.config,
            v207_baseline_ood_em=baselines[task],
            **spec,
        )
        records.append(rec)
        print(
            f"    -> status={rec['status']} hparam_em={rec['hparam_val_em']:.4f} "
            f"final_em={rec['final_test_em']:.4f} ood_em={rec['ood_test_em']:.4f} "
            f"(d_v207={rec['delta_ood_em_vs_v207']:+.4f}) "
            f"steps={rec['mean_steps_id']:.2f}/{rec['mean_steps_ood']:.2f} "
            f"params={rec['active_params']} time={rec['wall_s']:.1f}s rss={rec['peak_rss_mb']:.1f}MB"
        )

    total_wall_s = time.perf_counter() - t_global
    summary = {
        "schema_version": "2.0.8-full",
        "vera_version": "2.0.8",
        "git_sha": _get_git_sha(),
        "seed": args.seed,
        "environment": {
            "device": "cpu",
            "dtype": "float32",
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
        },
        "total_wall_s": round(total_wall_s, 3),
        "total_runs": len(records),
        "completed_runs": len(records),
        "v207_baselines_ood_em": baselines,
        "best_by_task_on_hparam_val": {},
        "runs": records,
    }

    for task in TASK_TO_GATE:
        cand = [r for r in records if r["task"] == task]
        if cand:
            best = max(cand, key=lambda r: (r["hparam_val_em"], r["hparam_val_pm"]))
            summary["best_by_task_on_hparam_val"][task] = {
                "experiment_id": best["experiment_id"],
                "topology": best["topology"],
                "hparam_val_em": best["hparam_val_em"],
                "final_test_em": best["final_test_em"],
                "ood_test_em": best["ood_test_em"],
                "ood_test_pm": best["ood_test_pm"],
                "delta_ood_em_vs_v207": best["delta_ood_em_vs_v207"],
                "status": best["status"],
            }

    out_json = args.out_dir / "full_recovery_experiments.json"
    out_csv = args.out_dir / "full_recovery_experiments.csv"
    _write_json(summary, out_json)
    _write_csv(records, out_csv)
    print(f"[v2.0.8-full] Wrote {out_json} and {out_csv} in {total_wall_s:.1f}s")


if __name__ == "__main__":
    main()
