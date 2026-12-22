"""V2.0.8 Benchmark Recovery Loop Runner (G1-G6).

Implements controlled CPU-only recovery experiments A-F on the 6 failed gates
from the V2.0.7 release audit (G1: parity_cumulative, G2: balanced_parens,
G3: sorting, G4: sequence_copy_reverse, G5: modular_arithmetic, G6: grid_symbolic).

Experiments:
  A: Training Scale / Duration (800/10ep, 2000/20ep, 5000/20ep; + 10k probe on G1)
  B: Specialized Causal Recurrence (causal_gru vs causal_bidir vs causal_gated, no global_ctx_mix) on G1, G2
  C: Task-Specific Topologies on G1/G2, G3/G4, and G6
  D: Recursive State / Halting Budget (t_max=6 vs 10 vs 12; eps_state=0.05, t_min=4) on G5, G6
  E: Intermediate-State / Deep Step Supervision (multistep_supervision False vs True) on G5, G3
  F: Curriculum Schedules (shuffled vs sample-matched curriculum replay_ratio=0.20) on G1, G2, G6

Outputs:
  - results/v2/v2.0.8/research_experiments.json
  - results/v2/v2.0.8/research_experiments.csv

STRICT HONESTY:
  - Selection decisions use hparam_val only (never final_test/ood_test).
  - Never fabricates, extrapolates, or relaxes any benchmark target.
  - Labels every run PASS / NOT MET / NOT RUN (CPU budget).
"""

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

WINNING_V206_INIT_NODES: list[str] = [
    "causal_gru",
    "causal_bidir",
    "causal_gated",
    "global_ctx_mix",
]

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
    exp_id: str,
    label: str,
    task: str,
    seed: int,
    train_samples: int,
    epochs: int,
    init_node_types: list[str],
    t_min: int = 2,
    t_max: int = 6,
    eps_state: float = 0.14,
    multistep_supervision: bool = True,
    multistep_weight: float = 0.25,
    curriculum: bool = False,
    replay_ratio: float = 0.20,
    val_samples: int = 200,
    batch_size: int = 32,
    lr: float = 0.002,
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
    cfg.computation.halting_mode = "hybrid"
    cfg.computation.t_min = int(t_min)
    cfg.computation.t_max = int(t_max)
    cfg.computation.eps_state = float(eps_state)
    cfg.computation.multistep_supervision = bool(multistep_supervision)
    cfg.computation.multistep_weight = float(multistep_weight)
    cfg.evolution.enabled = False

    spec = get_task_spec(task, profile=cfg.project.profile)
    loaders = build_task_dataloaders(
        spec,
        cfg,
        seed=seed,
        batch_size=batch_size,
        curriculum_enabled=curriculum,
        replay_ratio=replay_ratio if curriculum else 0.0,
    )

    model = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    active_params = int(count_active_params(model))
    total_params = int(count_total_params(model))

    t0 = time.perf_counter()
    rss_start = float(get_rss_mb())
    with tempfile.TemporaryDirectory(prefix=f"vera_v208_{exp_id}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_cfg = TrainConfig.from_vera_config(
            cfg,
            epochs=epochs,
            seed=seed,
            checkpoints_dir=str(tmp_path / "ckpts"),
            experiments_dir=str(tmp_path / "exps"),
            run_name=f"{task}_{exp_id}_{label}_s{seed}",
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

    train_time_s = time.perf_counter() - t0
    peak_rss_mb = max(rss_start, float(get_rss_mb()))

    evaluator = Evaluator(device="cpu", measure_latency=False)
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
        "exp_id": exp_id,
        "label": label,
        "gate": gate,
        "task": task,
        "seed": seed,
        "status": status,
        "gate_threshold_ood_em": threshold,
        "train_samples": train_samples,
        "epochs": epochs,
        "init_node_types": ",".join(init_node_types),
        "t_min": t_min,
        "t_max": t_max,
        "eps_state": eps_state,
        "multistep_supervision": multistep_supervision,
        "curriculum": curriculum,
        "replay_ratio": replay_ratio if curriculum else 0.0,
        "active_params": active_params,
        "total_params": total_params,
        "train_time_s": round(train_time_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "hparam_val_em": round(float(hparam_res.exact_match), 6),
        "hparam_val_pm": round(float(hparam_res.primary_metric), 6),
        "final_test_em": round(float(final_res.exact_match), 6),
        "final_test_pm": round(float(final_res.primary_metric), 6),
        "ood_test_em": round(ood_em, 6),
        "ood_test_pm": round(float(ood_res.primary_metric), 6),
        "avg_steps_id": round(float(final_res.mean_steps), 4),
        "avg_steps_ood": round(float(ood_res.mean_steps), 4),
        "v207_baseline_ood_em": round(v207_baseline_ood_em, 6),
        "delta_ood_em_vs_v207": round(ood_em - v207_baseline_ood_em, 6),
        "notes": "",
    }


def _not_run_record(
    *,
    exp_id: str,
    label: str,
    task: str,
    seed: int,
    train_samples: int,
    epochs: int,
    init_node_types: list[str],
    v207_baseline_ood_em: float,
    notes: str,
) -> dict[str, Any]:
    gate = TASK_TO_GATE[task]
    return {
        "exp_id": exp_id,
        "label": label,
        "gate": gate,
        "task": task,
        "seed": seed,
        "status": "NOT RUN",
        "gate_threshold_ood_em": GATE_THRESHOLDS_OOD[gate],
        "train_samples": train_samples,
        "epochs": epochs,
        "init_node_types": ",".join(init_node_types),
        "t_min": 2,
        "t_max": 6,
        "eps_state": 0.14,
        "multistep_supervision": True,
        "curriculum": False,
        "replay_ratio": 0.0,
        "active_params": 0,
        "total_params": 0,
        "train_time_s": 0.0,
        "peak_rss_mb": 0.0,
        "hparam_val_em": 0.0,
        "hparam_val_pm": 0.0,
        "final_test_em": 0.0,
        "final_test_pm": 0.0,
        "ood_test_em": 0.0,
        "ood_test_pm": 0.0,
        "avg_steps_id": 0.0,
        "avg_steps_ood": 0.0,
        "v207_baseline_ood_em": round(v207_baseline_ood_em, 6),
        "delta_ood_em_vs_v207": 0.0,
        "notes": notes,
    }


def build_experiment_matrix(seed: int = 42, smoke: bool = False) -> list[dict[str, Any]]:
    if smoke:
        return [
            dict(
                exp_id="A",
                label="scale_800_2ep_smoke",
                task="parity_cumulative",
                seed=seed,
                train_samples=160,
                epochs=2,
                init_node_types=WINNING_V206_INIT_NODES,
            )
        ]

    specs: list[dict[str, Any]] = []

    # Experiment A: Training Scale / Duration (G1-G6)
    for task in (
        "parity_cumulative",
        "balanced_parens",
        "sorting",
        "sequence_copy_reverse",
        "modular_arithmetic",
        "grid_symbolic",
    ):
        specs.append(
            dict(
                exp_id="A",
                label="scale_800_10ep",
                task=task,
                seed=seed,
                train_samples=800,
                epochs=10,
                init_node_types=WINNING_V206_INIT_NODES,
            )
        )
        specs.append(
            dict(
                exp_id="A",
                label="scale_2000_20ep",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
            )
        )
    # 5000-sample scaling on the fastest/closest gates (G1, G2, G5, G6)
    for task in ("parity_cumulative", "balanced_parens", "modular_arithmetic", "grid_symbolic"):
        specs.append(
            dict(
                exp_id="A",
                label="scale_5000_20ep",
                task=task,
                seed=seed,
                train_samples=5000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
            )
        )

    # Experiment B: Specialized Causal Recurrence (no global_ctx_mix) on G1, G2
    for task in ("parity_cumulative", "balanced_parens"):
        for node_type in ("causal_gru", "causal_bidir", "causal_gated"):
            specs.append(
                dict(
                    exp_id="B",
                    label=f"recurrence_{node_type}_only",
                    task=task,
                    seed=seed,
                    train_samples=2000,
                    epochs=20,
                    init_node_types=[node_type, node_type, node_type],
                )
            )

    # Experiment C: Task-Specific Topologies
    topo_map = {
        "parity_cumulative": ["causal_gru", "low_rank_ffn", "causal_gated"],
        "balanced_parens": ["causal_gru", "low_rank_ffn", "causal_gated"],
        "sorting": ["causal_bidir", "causal_bidir", "glu_mlp"],
        "sequence_copy_reverse": ["causal_bidir", "causal_bidir", "glu_mlp"],
        "grid_symbolic": ["token_conv_mix", "global_ctx_mix", "causal_bidir"],
    }
    for task, nodes in topo_map.items():
        specs.append(
            dict(
                exp_id="C",
                label=f"topo_{'_'.join(nodes)}",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=nodes,
            )
        )

    # Experiment D: Recursive State / Halting Budget on G5, G6
    for task in ("modular_arithmetic", "grid_symbolic"):
        specs.append(
            dict(
                exp_id="D",
                label="halt_t6_default",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
                t_min=2,
                t_max=6,
                eps_state=0.14,
            )
        )
        specs.append(
            dict(
                exp_id="D",
                label="halt_t10_tmin4_eps005",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
                t_min=4,
                t_max=10,
                eps_state=0.05,
            )
        )
        specs.append(
            dict(
                exp_id="D",
                label="halt_t12_tmin4_eps005",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
                t_min=4,
                t_max=12,
                eps_state=0.05,
            )
        )

    # Experiment E: Intermediate-State / Deep Step Supervision on G5, G3
    for task in ("modular_arithmetic", "sorting"):
        specs.append(
            dict(
                exp_id="E",
                label="supervision_final_only",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
                multistep_supervision=False,
            )
        )
        specs.append(
            dict(
                exp_id="E",
                label="supervision_multistep",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
                multistep_supervision=True,
                multistep_weight=0.25,
            )
        )

    # Experiment F: Curriculum Schedules on G1, G2, G6
    for task in ("parity_cumulative", "balanced_parens", "grid_symbolic"):
        specs.append(
            dict(
                exp_id="F",
                label="schedule_shuffled",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
                curriculum=False,
            )
        )
        specs.append(
            dict(
                exp_id="F",
                label="schedule_curriculum_r20",
                task=task,
                seed=seed,
                train_samples=2000,
                epochs=20,
                init_node_types=WINNING_V206_INIT_NODES,
                curriculum=True,
                replay_ratio=0.20,
            )
        )

    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0.8 Benchmark Recovery Loop (G1-G6)")
    parser.add_argument("--config", type=Path, default=Path("configs/v2_cpu_small.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/v2/v2.0.8"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=22.0)
    args = parser.parse_args()

    configure_cpu_threads(4)
    baselines = _load_v207_baselines(Path("results/v2/release_gate.json"))
    matrix = build_experiment_matrix(seed=args.seed, smoke=args.smoke)

    print(
        f"[v2.0.8] Starting {len(matrix)} runs on CPU (cuda={torch.cuda.is_available()}, "
        f"seed={args.seed}, max_minutes={args.max_minutes})"
    )

    t_global = time.perf_counter()
    records: list[dict[str, Any]] = []
    for idx, spec in enumerate(matrix, start=1):
        elapsed_min = (time.perf_counter() - t_global) / 60.0
        task = spec["task"]
        if not args.smoke and elapsed_min >= args.max_minutes:
            rec = _not_run_record(
                exp_id=spec["exp_id"],
                label=spec["label"],
                task=task,
                seed=spec["seed"],
                train_samples=spec["train_samples"],
                epochs=spec["epochs"],
                init_node_types=spec["init_node_types"],
                v207_baseline_ood_em=baselines[task],
                notes=f"NOT RUN (CPU budget {args.max_minutes}m reached at {elapsed_min:.2f}m)",
            )
            records.append(rec)
            print(f"[{idx}/{len(matrix)}] SKIP {rec['exp_id']}/{rec['label']} ({task}): {rec['notes']}")
            continue

        print(
            f"[{idx}/{len(matrix)}] RUN {spec['exp_id']}/{spec['label']} "
            f"task={task} N={spec['train_samples']} ep={spec['epochs']} ..."
        )
        rec = _run_single_experiment(
            base_cfg_path=args.config,
            v207_baseline_ood_em=baselines[task],
            **spec,
        )
        records.append(rec)
        print(
            f"    -> status={rec['status']} hparam_em={rec['hparam_val_em']:.4f} "
            f"ood_em={rec['ood_test_em']:.4f} (d_v207={rec['delta_ood_em_vs_v207']:+.4f}) "
            f"steps={rec['avg_steps_id']:.2f}/{rec['avg_steps_ood']:.2f} "
            f"params={rec['active_params']} time={rec['train_time_s']:.1f}s rss={rec['peak_rss_mb']:.1f}MB"
        )

    # Explicit NOT RUN record for 10000-sample sweep on slow tasks
    if not args.smoke:
        for task in ("sorting", "sequence_copy_reverse"):
            records.append(
                _not_run_record(
                    exp_id="A",
                    label="scale_10000_20ep",
                    task=task,
                    seed=args.seed,
                    train_samples=10000,
                    epochs=20,
                    init_node_types=WINNING_V206_INIT_NODES,
                    v207_baseline_ood_em=baselines[task],
                    notes="NOT RUN (CPU budget: 10000-sample sweep deferred for high-cost tasks)",
                )
            )

    total_wall_s = time.perf_counter() - t_global
    summary = {
        "schema_version": "2.0.8",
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
        "completed_runs": sum(1 for r in records if r["status"] != "NOT RUN"),
        "not_run_count": sum(1 for r in records if r["status"] == "NOT RUN"),
        "v207_baselines_ood_em": baselines,
        "best_by_task_on_hparam_val": {},
        "runs": records,
    }

    for task in TASK_TO_GATE:
        cand = [r for r in records if r["task"] == task and r["status"] != "NOT RUN"]
        if cand:
            best = max(cand, key=lambda r: (r["hparam_val_em"], r["hparam_val_pm"]))
            summary["best_by_task_on_hparam_val"][task] = {
                "exp_id": best["exp_id"],
                "label": best["label"],
                "hparam_val_em": best["hparam_val_em"],
                "final_test_em": best["final_test_em"],
                "ood_test_em": best["ood_test_em"],
                "delta_ood_em_vs_v207": best["delta_ood_em_vs_v207"],
                "status": best["status"],
            }

    out_json = args.out_dir / "research_experiments.json"
    out_csv = args.out_dir / "research_experiments.csv"
    _write_json(summary, out_json)
    _write_csv(records, out_csv)
    print(f"[v2.0.8] Wrote {out_json} and {out_csv} in {total_wall_s:.1f}s")


if __name__ == "__main__":
    main()
