"""Phase 5 smoke tests for BenchmarkRunner, AblationRunner, and OODLengthSweep."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from vera.data.tasks import get_task_spec
from vera.evaluation import (
    DEFAULT_ABLATIONS,
    DEFAULT_BENCHMARK_MODELS,
    AblationRunner,
    BenchmarkRunner,
    OODLengthSweep,
)
from vera.models.baselines import MLPBaseline
from vera.models.vera_model import VERAModel
from vera.utils.config import load_config


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _assert_finite(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_finite(v)


def test_benchmark_runner_smoke(tmp_path: Path) -> None:
    """BenchmarkRunner runs all 6 model families across 2 seeds and exports CSV/JSON mean±std."""
    cfg_path = _repo_root() / "configs" / "cpu_small.yaml"
    runner = BenchmarkRunner(config=cfg_path)
    out_dir = tmp_path / "bench_tables"

    summary = runner.run(
        tasks=["parity_cumulative"],
        models=DEFAULT_BENCHMARK_MODELS,
        seeds=[42, 123],
        epochs=1,
        batch_size=32,
        sample_overrides={"train": 64, "val": 32, "test": 32, "ood_test": 32},
        output_dir=out_dir,
    )

    _assert_finite(summary)
    assert len(summary["aggregated"]) == len(DEFAULT_BENCHMARK_MODELS)
    assert len(summary["runs"]) == len(DEFAULT_BENCHMARK_MODELS) * 2
    for row in summary["aggregated"]:
        assert row["num_seeds"] == 2
        assert 0.0 <= row["test_accuracy_mean"] <= 1.0
        assert row["test_accuracy_std"] >= 0.0
        assert row["active_params_mean"] > 0.0

    json_path = Path(summary["artifacts"]["json"])
    csv_path = Path(summary["artifacts"]["csv"])
    runs_csv_path = Path(summary["artifacts"]["runs_csv"])
    assert json_path.is_file()
    assert csv_path.is_file()
    assert runs_csv_path.is_file()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed["aggregated"]) == len(DEFAULT_BENCHMARK_MODELS)

    with csv_path.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == len(DEFAULT_BENCHMARK_MODELS)
    assert "test_accuracy_mean" in csv_rows[0]
    assert "test_accuracy_std" in csv_rows[0]


def test_ablation_runner_smoke(tmp_path: Path) -> None:
    """AblationRunner executes all 6 ablations across 2 seeds and computes deltas vs vera_full."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    cfg.evolution.warmup_epochs = 1
    cfg.evolution.interval_epochs = 1
    cfg.evolution.trial_steps = 2
    cfg.evolution.ablation_probe_batches = 1

    runner = AblationRunner(config=cfg)
    out_dir = tmp_path / "ablation_tables"

    summary = runner.run(
        tasks=["parity_cumulative"],
        ablations=DEFAULT_ABLATIONS,
        seeds=[42, 123],
        epochs=2,
        batch_size=32,
        sample_overrides={"train": 64, "val": 32, "test": 32, "ood_test": 32},
        output_dir=out_dir,
    )

    _assert_finite(summary)
    assert len(summary["aggregated"]) == len(DEFAULT_ABLATIONS)
    by_var = {r["variant"]: r for r in summary["aggregated"]}
    assert by_var["vera_full"]["delta_accuracy_vs_full"] == 0.0
    assert by_var["fixed_depth_T4"]["mean_steps_mean"] == 4.0
    assert by_var["fixed_depth_T8"]["mean_steps_mean"] == 8.0
    assert Path(summary["artifacts"]["json"]).is_file()
    assert Path(summary["artifacts"]["csv"]).is_file()


def test_ood_length_sweep(tmp_path: Path) -> None:
    """OODLengthSweep evaluates models across unseen lengths with t_max scaling and exports files."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    sweep = OODLengthSweep()

    for task_name, lengths in (
        ("parity_cumulative", (8, 16, 24, 32)),
        ("ood_length_gen", (8, 16, 24)),
    ):
        spec = get_task_spec(task_name, profile="cpu_small")
        models = {
            "vera_full": VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid"),
            "mlp": MLPBaseline.from_task_spec(spec, cfg),
        }
        res = sweep.run(
            models_by_name=models,
            task_name=task_name,
            lengths=lengths,
            num_samples=32,
            batch_size=16,
            seed=42,
            scale_t_with_length=True,
            output_dir=tmp_path / "ood",
        )
        _assert_finite(res)
        assert set(res["by_model"].keys()) == {"vera_full", "mlp"}
        vera_rows = res["by_model"]["vera_full"]
        assert [r["length"] for r in vera_rows] == list(lengths)
        assert vera_rows[-1]["eval_t_max"] >= vera_rows[0]["eval_t_max"]
        assert Path(res["artifacts"]["json"]).is_file()
        assert Path(res["artifacts"]["csv"]).is_file()
