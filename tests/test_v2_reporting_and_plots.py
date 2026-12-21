"""Test Category 18: V2 reporting artifact schemas, 300-DPI headless plots, and docs integrity."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import pytest

from vera.visualization.plots import (
    DEFAULT_DPI,
    plot_architecture_evolution,
    plot_graph_topology,
    plot_halting_distribution,
    plot_ood_generalization,
    plot_pareto_frontier,
    plot_training_curves,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_V2 = REPO_ROOT / "results" / "v2"
DOCS_V2 = REPO_ROOT / "docs" / "v2"


def _load_json(path: Path) -> dict:
    assert path.is_file(), f"Missing JSON artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data, f"JSON artifact must be non-empty object: {path}"
    return data


def _load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    assert path.is_file(), f"Missing CSV artifact: {path}"
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    assert header, f"CSV missing header: {path}"
    assert rows, f"CSV has zero data rows: {path}"
    return header, rows


def test_v1_freeze_manifest_schema() -> None:
    data = _load_json(RESULTS_V2 / "v1_freeze_manifest.json")
    required = {
        "audit_milestone",
        "manifest_version",
        "generated_utc",
        "environment",
        "git",
        "config_hashes_sha256",
        "results_hashes_sha256",
        "seeds",
        "test_suite_verification",
        "cli_and_checkpoint_verification",
        "v1_baseline_snapshot",
        "verified_components",
        "identified_discrepancies_and_risks",
    }
    missing = required - set(data.keys())
    assert not missing, f"Missing keys in v1_freeze_manifest.json: {sorted(missing)}"
    assert data["audit_milestone"] == "V2.0.1"
    assert isinstance(data["config_hashes_sha256"], dict) and data["config_hashes_sha256"]


def test_v2_0_1_baseline_artifacts_schema() -> None:
    data = _load_json(RESULTS_V2 / "v2.0.1" / "baseline_summary.json")
    assert {"metadata", "runs", "v2_targets"} <= set(data.keys())
    assert isinstance(data["runs"], list) and len(data["runs"]) == 18

    header, rows = _load_csv(RESULTS_V2 / "v2.0.1" / "baseline_runs.csv")
    required_cols = {
        "task",
        "variant",
        "seed",
        "vera_version",
        "active_params",
        "init_nodes",
        "final_nodes",
        "test_accuracy",
        "test_exact_match",
        "ood_accuracy",
        "ood_exact_match",
        "mean_steps",
        "compute_savings_vs_tmax",
        "dataset_sha256",
    }
    assert required_cols <= set(header)
    assert len(rows) == 18
    for row in rows:
        assert row["vera_version"] in {"1.0.0", "2.0.1"}
        assert int(row["active_params"]) <= 250_000


def test_v2_0_2_causal_artifacts_schema() -> None:
    data = _load_json(RESULTS_V2 / "v2.0.2" / "causal_comparison.json")
    assert {"metadata", "runs", "selection", "v2_targets"} <= set(data.keys())
    assert isinstance(data["runs"], list) and len(data["runs"]) == 35

    header, rows = _load_csv(RESULTS_V2 / "v2.0.2" / "causal_comparison.csv")
    required_cols = {
        "task",
        "variant",
        "seed",
        "vera_version",
        "active_params",
        "hparam_val_accuracy",
        "final_test_accuracy",
        "final_test_exact_match",
        "ood_test_accuracy",
        "mean_steps",
        "step_flops_per_token",
        "dataset_sha256",
    }
    assert required_cols <= set(header)
    assert len(rows) == 35
    variants = {r["variant"] for r in rows}
    assert {"vera_causal_bidir", "vera_causal_gated", "vera_causal_gru", "vera_causal_conv_scan"} <= variants


def test_v2_0_3_evolution_artifacts_schema() -> None:
    data = _load_json(RESULTS_V2 / "v2.0.3" / "evolution_comparison.json")
    assert {"metadata", "rollback_safety_check", "runs", "selection"} <= set(data.keys())
    assert isinstance(data["runs"], list) and len(data["runs"]) == 12

    header, rows = _load_csv(RESULTS_V2 / "v2.0.3" / "evolution_comparison.csv")
    required_cols = {
        "task",
        "variant",
        "seed",
        "vera_version",
        "evolution_enabled",
        "active_params",
        "init_nodes",
        "final_nodes",
        "evolution_cycles",
        "accepted_decisions",
        "rejected_decisions",
        "hparam_val_accuracy",
        "final_test_accuracy",
        "ood_test_accuracy",
        "dataset_sha256",
    }
    assert required_cols <= set(header)
    assert len(rows) == 12
    assert {r["variant"] for r in rows} == {"no_evolution", "rule_based_v2", "learned_controller_exp"}


def test_v2_0_4_halting_artifacts_schema() -> None:
    data = _load_json(RESULTS_V2 / "v2.0.4" / "halting_comparison.json")
    required = {
        "benchmark",
        "config_path",
        "config_sha256",
        "five_split",
        "mode_summary",
        "runs",
        "vera_version",
    }
    assert required <= set(data.keys())
    assert data["five_split"] is True
    assert isinstance(data["runs"], list) and len(data["runs"]) == 30

    header, rows = _load_csv(RESULTS_V2 / "v2.0.4" / "halting_comparison.csv")
    required_cols = {
        "task",
        "halting_mode",
        "seed",
        "vera_version",
        "active_params",
        "hparam_val_compute_savings_pct",
        "final_test_accuracy",
        "final_test_mean_steps",
        "final_test_compute_savings_pct",
        "ood_test_compute_savings_pct",
        "dataset_sha256",
    }
    assert required_cols <= set(header)
    assert len(rows) == 30
    assert {r["halting_mode"] for r in rows} == {
        "fixed",
        "convergence",
        "ponder",
        "hybrid",
        "confidence",
    }


def test_v2_0_5_curriculum_artifacts_schema() -> None:
    data = _load_json(RESULTS_V2 / "v2.0.5" / "curriculum_comparison.json")
    assert {
        "benchmark",
        "config_path",
        "config_sha256",
        "protocol",
        "runs",
        "summary",
        "vera_version",
    } <= set(data.keys())
    assert isinstance(data["runs"], list) and len(data["runs"]) == 12

    header, rows = _load_csv(RESULTS_V2 / "v2.0.5" / "curriculum_comparison.csv")
    required_cols = {
        "task",
        "training_mode",
        "halting_mode",
        "eval_type",
        "eval_label",
        "split",
        "primary_metric",
        "exact_match",
        "mean_steps",
        "compute_savings_pct",
        "samples_seen",
        "optimizer_steps",
        "active_params",
        "seed",
    }
    assert required_cols <= set(header)
    assert len(rows) == 86
    assert {r["training_mode"] for r in rows} == {"shuffled", "curriculum"}


def test_headless_300dpi_plots_render(tmp_path: Path) -> None:
    assert matplotlib.get_backend().lower() == "agg"
    assert DEFAULT_DPI == 300

    p1 = plot_training_curves(
        {
            "rule_based_v2": {
                "epochs": [1, 2, 3],
                "train_loss": [1.1, 0.7, 0.4],
                "val_loss": [1.2, 0.8, 0.5],
                "val_metric": [0.55, 0.72, 0.85],
            },
            "no_evolution": {
                "epochs": [1, 2, 3],
                "train_loss": [1.1, 0.75, 0.5],
                "val_loss": [1.2, 0.85, 0.6],
                "val_metric": [0.55, 0.68, 0.79],
            },
        },
        tmp_path / "training_curves.png",
        dpi=300,
    )
    p2 = plot_halting_distribution(
        {
            "hybrid": {2: 20, 3: 30, 4: 25, 6: 25},
            "fixed": {6: 100},
        },
        tmp_path / "halting_dist.png",
        dpi=300,
    )
    p3 = plot_pareto_frontier(
        [
            {"label": "vera_v2", "accuracy": 0.77, "active_params": 25889, "latency_ms": 0.71},
            {"label": "static", "accuracy": 0.68, "active_params": 26931, "latency_ms": 0.55},
            {"label": "gru", "accuracy": 0.69, "active_params": 21747, "latency_ms": 0.23},
        ],
        tmp_path / "pareto.png",
        dpi=300,
    )
    p4 = plot_ood_generalization(
        {
            "shuffled": {16: 0.71, 32: 0.73, 64: 0.73, 128: 0.705},
            "curriculum": {16: 0.53, 32: 0.55, 64: 0.54, 128: 0.535},
        },
        tmp_path / "ood_gen.png",
        id_max_len=16,
        dpi=300,
    )
    p5 = plot_graph_topology(
        {
            "hidden_dim": 48,
            "nodes": [
                {"node_id": "n0", "node_type": "low_rank_ffn", "rank": 24, "topo_order": 100, "age": 4},
                {"node_id": "n1", "node_type": "causal_bidir", "rank": 24, "topo_order": 200, "age": 4},
                {"node_id": "n2", "node_type": "global_ctx_mix", "rank": 24, "topo_order": 300, "age": 2},
            ],
            "edges": [
                {"src": "__in__", "dst": "n0"},
                {"src": "n0", "dst": "n1"},
                {"src": "n1", "dst": "n2"},
                {"src": "n2", "dst": "__out__"},
            ],
        },
        tmp_path / "topology.png",
        node_utilities={"n0": 0.62, "n1": 0.91, "n2": 0.44},
        dpi=300,
    )
    p6 = plot_architecture_evolution(
        [
            {"cycle": 1, "score_before": 0.95, "score_after": 0.89, "params_after": 24500, "nodes_after": 4, "accepted": True},
            {"cycle": 2, "score_before": 0.89, "score_after": 0.92, "params_after": 28000, "nodes_after": 5, "accepted": False},
            {"cycle": 3, "score_before": 0.89, "score_after": 0.82, "params_after": 25889, "nodes_after": 5, "accepted": True},
        ],
        tmp_path / "evolution.png",
        dpi=300,
    )

    for png in (p1, p2, p3, p4, p5, p6):
        assert png.is_file(), f"Plot not written: {png}"
        raw = png.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG header: {png}"
        assert len(raw) > 5_000, f"Unexpectedly small PNG ({len(raw)} bytes): {png}"


@pytest.mark.parametrize(
    "doc_name",
    [
        "roadmap_v2_a_to_z.md",
        "v1_baseline_audit.md",
        "v2_architecture.md",
        "v2_mathematical_model.md",
        "v2_benchmark_suite.md",
        "v2_causal_primitive_findings.md",
        "v2_plasticity_and_evolution_findings.md",
        "v2_adaptive_compute_and_curriculum_findings.md",
    ],
)
def test_v2_core_docs_exist_and_non_empty(doc_name: str) -> None:
    path = DOCS_V2 / doc_name
    assert path.is_file(), f"Missing V2 doc: {path}"
    text = path.read_text(encoding="utf-8").strip()
    assert len(text) > 100, f"V2 doc is unexpectedly short: {path}"


@pytest.mark.parametrize("minor", [1, 2, 3, 4, 5])
def test_v2_version_findings_docs_exist_and_non_empty(minor: int) -> None:
    path = DOCS_V2 / "versions" / f"v2.0.{minor}_findings.md"
    assert path.is_file(), f"Missing version findings doc: {path}"
    text = path.read_text(encoding="utf-8").strip()
    assert len(text) > 100, f"Version findings doc is unexpectedly short: {path}"
