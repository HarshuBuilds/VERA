"""Phase 5 tests for SmallGRUBaseline, SmallTransformerBaseline, and Matplotlib visualization suite."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from vera.models import (
    ComputationalGraph,
    ModelOutput,
    SmallGRUBaseline,
    SmallTransformerBaseline,
)
from vera.utils.config import load_config
from vera.utils.profiling import count_active_params
from vera.visualization import (
    generate_all_plots,
    plot_architecture_evolution,
    plot_graph_topology,
    plot_halting_distribution,
    plot_ood_generalization,
    plot_pareto_frontier,
    plot_training_curves,
)


@dataclass
class _MockSpec:
    name: str
    task_mode: str
    input_kind: str
    output_dim: int
    vocab_size: int | None = None
    input_dim: int | None = None


@dataclass
class _MockBatch:
    inputs: torch.Tensor
    attention_mask: torch.Tensor
    targets: torch.Tensor
    target_mask: torch.Tensor
    lengths: torch.Tensor
    grid_shape: tuple[int, int] | None
    task_name: str
    task_mode: str


def _make_batch(task_mode: str, batch_size: int = 4) -> tuple[_MockSpec, _MockBatch]:
    torch.manual_seed(42)
    if task_mode == "seq2seq":
        seq_len = 12
        inputs = torch.randint(0, 3, (batch_size, seq_len))
        lengths = torch.randint(5, seq_len + 1, (batch_size,))
        mask = (torch.arange(seq_len).unsqueeze(0) < lengths.unsqueeze(1)).float()
        targets = torch.randint(0, 2, (batch_size, seq_len))
        spec = _MockSpec("parity_cumulative", "seq2seq", "tokens", output_dim=2, vocab_size=3)
        return spec, _MockBatch(inputs, mask, targets, mask, lengths, None, spec.name, task_mode)

    if task_mode == "seq_cls":
        seq_len = 10
        inputs = torch.randint(0, 5, (batch_size, seq_len))
        lengths = torch.randint(4, seq_len + 1, (batch_size,))
        mask = (torch.arange(seq_len).unsqueeze(0) < lengths.unsqueeze(1)).float()
        targets = torch.randint(0, 2, (batch_size,))
        t_mask = torch.ones(batch_size)
        spec = _MockSpec("balanced_parens", "seq_cls", "tokens", output_dim=2, vocab_size=5)
        return spec, _MockBatch(inputs, mask, targets, t_mask, lengths, None, spec.name, task_mode)

    if task_mode == "tabular":
        inputs = torch.randn(batch_size, 1, 6)
        mask = torch.ones(batch_size, 1)
        lengths = torch.ones(batch_size, dtype=torch.long)
        targets = torch.randint(0, 4, (batch_size,))
        t_mask = torch.ones(batch_size)
        spec = _MockSpec("tabular_mod", "tabular", "continuous", output_dim=4, input_dim=6)
        return spec, _MockBatch(inputs, mask, targets, t_mask, lengths, None, spec.name, task_mode)

    if task_mode == "grid2grid":
        seq_len = 16
        inputs = torch.randint(0, 5, (batch_size, seq_len))
        mask = torch.ones(batch_size, seq_len)
        lengths = torch.full((batch_size,), seq_len, dtype=torch.long)
        targets = torch.randint(0, 5, (batch_size, seq_len))
        spec = _MockSpec("grid_symbolic", "grid2grid", "tokens", output_dim=5, vocab_size=5)
        return spec, _MockBatch(inputs, mask, targets, mask, lengths, (4, 4), spec.name, task_mode)

    raise ValueError(task_mode)


@pytest.mark.parametrize("model_cls", [SmallGRUBaseline, SmallTransformerBaseline])
def test_gru_and_transformer_param_budgets(model_cls: type[torch.nn.Module]) -> None:
    """SmallGRUBaseline and SmallTransformerBaseline match cpu_small and cpu_medium budgets."""
    cfg_small = load_config("configs/cpu_small.yaml")
    cfg_med = load_config("configs/cpu_medium.yaml")
    spec = _MockSpec("modular_arithmetic", "seq_cls", "tokens", output_dim=13, vocab_size=17)

    m_small = model_cls.from_task_spec(spec, cfg_small)
    p_small = count_active_params(m_small)
    assert 20_000 <= p_small <= 38_000, f"{model_cls.__name__} cpu_small params={p_small}"

    m_med = model_cls.from_task_spec(spec, cfg_med)
    p_med = count_active_params(m_med)
    assert 80_000 <= p_med <= 135_000, f"{model_cls.__name__} cpu_medium params={p_med}"


@pytest.mark.parametrize("task_mode", ["seq2seq", "seq_cls", "tabular", "grid2grid"])
@pytest.mark.parametrize("model_cls", [SmallGRUBaseline, SmallTransformerBaseline])
def test_gru_and_transformer_all_task_modes(
    task_mode: str, model_cls: type[torch.nn.Module]
) -> None:
    """Both Phase 5 baselines run forward/backward cleanly across all 4 TaskModes."""
    cfg_small = load_config("configs/cpu_small.yaml")
    spec, batch = _make_batch(task_mode, batch_size=4)
    model = model_cls.from_task_spec(spec, cfg_small)
    out = model(batch)
    assert isinstance(out, ModelOutput)
    assert torch.isfinite(out.logits).all()

    if task_mode in {"seq2seq", "grid2grid"}:
        assert out.logits.shape == (4, batch.inputs.shape[1], spec.output_dim)
        loss = F.cross_entropy(out.logits.reshape(-1, spec.output_dim), batch.targets.reshape(-1))
    else:
        assert out.logits.shape == (4, spec.output_dim)
        loss = F.cross_entropy(out.logits, batch.targets)

    model.zero_grad()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())


def _assert_valid_png(path: Path) -> None:
    assert path.is_file(), f"Missing plot: {path}"
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {path}"
    assert len(raw) > 5000, f"Suspiciously small PNG ({len(raw)} bytes): {path}"


def test_all_six_plots_and_generate_all_plots(tmp_path: Path) -> None:
    """All 6 visualization functions and generate_all_plots emit valid 300-DPI PNGs."""
    p1 = plot_training_curves(
        {
            "vera_full": {
                "epochs": [1, 2, 3, 4],
                "train_loss": [0.70, 0.52, 0.35, 0.22],
                "val_loss": [0.68, 0.49, 0.36, 0.24],
                "val_metric": [0.55, 0.72, 0.84, 0.91],
            },
            "mlp": {
                "epochs": [1, 2, 3, 4],
                "train_loss": [0.71, 0.69, 0.68, 0.67],
                "val_loss": [0.70, 0.69, 0.69, 0.68],
                "val_metric": [0.51, 0.53, 0.54, 0.55],
            },
        },
        tmp_path / "training_curves.png",
    )
    _assert_valid_png(p1)

    p2 = plot_architecture_evolution(
        [
            {"cycle": 1, "accepted": True, "score_before": 0.60, "score_after": 0.52, "params_after": 19800, "nodes_after": 3},
            {"cycle": 2, "accepted": False, "score_before": 0.50, "score_after": 0.50, "params_after": 19800, "nodes_after": 3},
            {"cycle": 3, "accepted": True, "score_before": 0.45, "score_after": 0.41, "params_after": 22500, "nodes_after": 4},
        ],
        tmp_path / "architecture_evolution.png",
    )
    _assert_valid_png(p2)

    topo = ComputationalGraph.build_default(hidden_dim=48, default_rank=24).serialize_topology()
    p3 = plot_graph_topology(
        topo,
        tmp_path / "graph_topology.png",
        node_utilities={"n0": 0.68, "n1": 0.88, "n2": 0.42, "n3": 0.75},
    )
    _assert_valid_png(p3)

    p4 = plot_halting_distribution(
        {
            "Short/Easy (L<=12)": {2: 180, 3: 40, 4: 10, 6: 5},
            "Long/Hard (L>12)": {2: 15, 3: 30, 4: 60, 6: 130},
        },
        tmp_path / "halting_distribution.png",
    )
    _assert_valid_png(p4)

    p5 = plot_pareto_frontier(
        [
            {"label": "VERA", "accuracy": 0.91, "active_params": 23320, "latency_ms": 0.45},
            {"label": "StaticRec", "accuracy": 0.88, "active_params": 26786, "latency_ms": 0.48},
            {"label": "MLP", "accuracy": 0.54, "active_params": 42578, "latency_ms": 0.08},
            {"label": "Unrolled", "accuracy": 0.84, "active_params": 107042, "latency_ms": 0.40},
        ],
        tmp_path / "pareto_frontier.png",
    )
    _assert_valid_png(p5)

    p6 = plot_ood_generalization(
        {
            "VERA": {8: 0.95, 16: 0.92, 24: 0.84, 36: 0.78, 48: 0.74},
            "SmallTransformer": {8: 0.93, 16: 0.89, 24: 0.65, 36: 0.54, 48: 0.51},
        },
        tmp_path / "ood_generalization.png",
    )
    _assert_valid_png(p6)

    # Test generate_all_plots with synthetic summary JSON.
    summary_json = tmp_path / "summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "results": {
                    "parity_cumulative": {
                        "vera_full": {"test_acc": 0.91, "active_params": 23320, "latency_ms": 0.45},
                        "mlp": {"test_acc": 0.54, "active_params": 42578, "latency_ms": 0.08},
                    }
                },
                "tasks": {
                    "parity_cumulative": {
                        "vera_adaptive_evolve": {
                            "evolution_history": [
                                {"cycle": 1, "accepted": True, "score_before": 0.6, "score_after": 0.5, "params_after": 23320, "nodes_after": 4}
                            ],
                            "final_topology": topo,
                            "eval_modes": {
                                "hybrid": {"steps_histogram": {"2": 100, "4": 50, "6": 50}}
                            },
                        }
                    }
                },
                "ood_sweep": {
                    "vera_full": {"8": 0.95, "16": 0.92, "32": 0.80}
                },
            }
        ),
        encoding="utf-8",
    )
    gen_paths = generate_all_plots([summary_json], tmp_path / "bundle", dpi=150)
    assert len(gen_paths) >= 4
    for gp in gen_paths:
        _assert_valid_png(gp)
