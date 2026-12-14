"""Phase 1 acceptance tests for VERA core recursive components and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from vera.models import (
    MLPBaseline,
    ModelOutput,
    StaticRecursiveModel,
    UnrolledResNet,
)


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


@dataclass
class _MockSpec:
    name: str
    task_mode: str
    input_kind: str
    output_dim: int
    vocab_size: int | None = None
    input_dim: int | None = None


def _count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _make_batch(task_mode: str, batch_size: int = 8) -> tuple[_MockSpec, _MockBatch]:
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
        grid_shape = (4, 4)
        seq_len = 16
        inputs = torch.randint(0, 5, (batch_size, seq_len))
        mask = torch.ones(batch_size, seq_len)
        lengths = torch.full((batch_size,), seq_len, dtype=torch.long)
        targets = torch.randint(0, 5, (batch_size, seq_len))
        spec = _MockSpec("grid_symbolic", "grid2grid", "tokens", output_dim=5, vocab_size=5)
        return spec, _MockBatch(inputs, mask, targets, mask, lengths, grid_shape, spec.name, task_mode)

    raise ValueError(f"Unknown task_mode: {task_mode}")


def test_recursive_core_stability_t32() -> None:
    """Running RecursiveCore for T=32 steps remains finite, bounded, and mask-clean."""
    spec, batch = _make_batch("seq2seq", batch_size=6)
    model = StaticRecursiveModel(
        input_kind=spec.input_kind,
        output_dim=spec.output_dim,
        task_mode=spec.task_mode,
        hidden_dim=48,
        vocab_size=spec.vocab_size,
        t_steps=32,
    )
    out = model(batch)
    assert isinstance(out, ModelOutput)
    assert len(out.all_step_logits) == 32
    assert len(out.state_residuals) == 32
    assert torch.isfinite(out.logits).all()
    assert torch.equal(out.steps_taken, torch.full((6,), 32, dtype=torch.long))

    for step_logits in out.all_step_logits:
        assert torch.isfinite(step_logits).all()
        assert step_logits.abs().max().item() < 100.0

    for res in out.state_residuals:
        assert torch.isfinite(res).all()
        assert (res >= 0).all()


def test_param_budget_cpu_small_and_medium() -> None:
    """StaticRecursiveModel matches CPU-small (10k-100k) and CPU-medium (<=250k) budgets."""
    small_model = StaticRecursiveModel(
        input_kind="tokens",
        output_dim=13,
        task_mode="seq_cls",
        hidden_dim=48,
        vocab_size=21,
        t_steps=6,
    )
    small_params = _count_params(small_model)
    assert 10_000 <= small_params <= 100_000, f"small_params={small_params}"

    medium_model = StaticRecursiveModel(
        input_kind="tokens",
        output_dim=13,
        task_mode="seq_cls",
        hidden_dim=96,
        vocab_size=21,
        t_steps=8,
    )
    medium_params = _count_params(medium_model)
    assert 10_000 <= medium_params <= 250_000, f"medium_params={medium_params}"


def test_gradient_propagation_across_recursive_steps() -> None:
    """Gradients flow across unrolled recursive steps to input, encoder, core, and decoder."""
    spec, batch = _make_batch("seq2seq", batch_size=4)
    model = StaticRecursiveModel(
        input_kind=spec.input_kind,
        output_dim=spec.output_dim,
        task_mode=spec.task_mode,
        hidden_dim=48,
        vocab_size=spec.vocab_size,
        t_steps=6,
    )
    out = model(batch)
    loss = F.cross_entropy(
        out.logits.reshape(-1, spec.output_dim),
        batch.targets.reshape(-1),
    )
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


@pytest.mark.parametrize("task_mode", ["seq2seq", "seq_cls", "tabular", "grid2grid"])
@pytest.mark.parametrize("model_cls", [StaticRecursiveModel, MLPBaseline, UnrolledResNet])
def test_baselines_forward_backward_all_task_modes(
    task_mode: str, model_cls: type[torch.nn.Module]
) -> None:
    """All Phase 1 models handle all 4 TaskModes cleanly via from_task_spec."""
    spec, batch = _make_batch(task_mode, batch_size=4)
    cfg: dict[str, Any] = {
        "model": {"hidden_dim": 48, "damping": 0.5, "max_step_embed": 64, "pos_encoding": "sinusoidal"},
        "computation": {"t_max": 4},
    }
    model = model_cls.from_task_spec(spec, cfg)
    out = model(batch)

    assert "logits" in out
    assert torch.equal(out["logits"], out.logits)
    assert torch.isfinite(out.logits).all()

    if task_mode in {"seq2seq", "grid2grid"}:
        assert out.logits.shape == (4, batch.inputs.shape[1], spec.output_dim)
        loss = F.cross_entropy(out.logits.reshape(-1, spec.output_dim), batch.targets.reshape(-1))
    else:
        assert out.logits.shape == (4, spec.output_dim)
        loss = F.cross_entropy(out.logits, batch.targets)

    model.zero_grad()
    loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters()
    )
    assert has_grad


def test_sinusoidal_ood_extrapolation_beyond_buffers() -> None:
    """InputAdapter and RecursiveCore extrapolate cleanly beyond precomputed PE buffer sizes."""
    model = StaticRecursiveModel(
        input_kind="tokens",
        output_dim=2,
        task_mode="seq2seq",
        hidden_dim=32,
        vocab_size=3,
        max_step_embed=4,
        t_steps=10,
    )
    model.input_adapter.pos_enc.pe_1d = model.input_adapter.pos_enc.pe_1d[:8]
    batch = {
        "inputs": torch.randint(0, 3, (2, 24)),
        "attention_mask": torch.ones(2, 24),
        "grid_shape": None,
    }
    out = model(batch, t_max_override=12)
    assert out.logits.shape == (2, 24, 2)
    assert torch.isfinite(out.logits).all()
    assert torch.equal(out.steps_taken, torch.full((2,), 12, dtype=torch.long))
