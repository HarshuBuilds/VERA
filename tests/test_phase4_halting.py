"""Phase 4 acceptance tests for AdaptiveComputationController, PonderHaltingHead, and halting modes."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vera.computation import (
    AdaptiveComputationController,
    AdaptiveOutput,
    ConvergenceMonitor,
    HaltingMode,
    PonderHaltingHead,
)
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.models import VERAModel
from vera.models.core import RMSNorm
from vera.utils.config import load_config


@pytest.mark.parametrize("t_max", [2, 6, 8, 16])
def test_ponder_distribution_simplex(t_max: int) -> None:
    """Ponder step distribution sums to 1 within 1e-6 and stays non-negative for any T_max."""
    torch.manual_seed(42)
    head = PonderHaltingHead(hidden_dim=48)
    raw_probs = torch.rand(12, t_max).clamp(1e-5, 1.0 - 1e-5)
    dist = PonderHaltingHead.build_step_distribution(raw_probs)

    assert dist.shape == (12, t_max)
    assert (dist >= 0.0).all()
    row_sums = dist.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones(12), atol=1e-6)

    # Also verify full VERAModel in PONDER training & eval modes.
    cfg = load_config("configs/cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", cfg, seed=42)
    batch = next(iter(loaders["train"]))

    model = VERAModel.from_task_spec(spec, cfg, t_steps=t_max, halting_mode=HaltingMode.PONDER)
    model.train()
    out_train = model(batch)
    assert isinstance(out_train, AdaptiveOutput)
    assert len(out_train.all_step_logits) == t_max
    assert out_train.step_distribution is not None
    assert out_train.step_distribution.shape == (batch.batch_size, t_max)
    assert (out_train.step_distribution >= 0.0).all()
    assert torch.allclose(
        out_train.step_distribution.sum(dim=-1), torch.ones(batch.batch_size), atol=1e-6
    )

    model.eval()
    with torch.no_grad():
        out_eval = model(batch)
    assert out_eval.step_distribution is not None
    assert torch.allclose(
        out_eval.step_distribution.sum(dim=-1), torch.ones(batch.batch_size), atol=1e-6
    )


@pytest.mark.parametrize("mode", list(HaltingMode))
def test_hard_limit_t_max(mode: HaltingMode) -> None:
    """steps_taken strictly obeys T_min <= steps_taken <= T_max across all HaltingModes."""
    torch.manual_seed(7)
    cfg = load_config("configs/cpu_small.yaml")
    spec = get_task_spec("balanced_parens", profile="cpu_small")
    loaders = build_task_dataloaders("balanced_parens", cfg, seed=42)
    batch = next(iter(loaders["val"]))

    t_min = cfg.computation.t_min
    t_max = cfg.computation.t_max
    model = VERAModel.from_task_spec(spec, cfg, halting_mode=mode)

    model.train()
    out_train = model(batch)
    assert (out_train.steps_taken >= t_min).all()
    assert (out_train.steps_taken <= t_max).all()

    model.eval()
    with torch.no_grad():
        out_eval = model(batch)
        assert (out_eval.steps_taken >= t_min).all()
        assert (out_eval.steps_taken <= t_max).all()

        out_override = model(batch, t_max_override=4)
        assert (out_override.steps_taken >= t_min).all()
        assert (out_override.steps_taken <= 4).all()


class _MixedConvergenceCore(nn.Module):
    """Toy core where sample group 0 is constant (converged) and group 1 oscillates."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[int] = []

    def step(
        self,
        h_t: torch.Tensor,
        u: torch.Tensor,
        attention_mask: torch.Tensor | None,
        t: int,
        **_: object,
    ) -> torch.Tensor:
        self.calls.append(h_t.shape[0])
        # Use u[:, 0, 0] > 0 to mark oscillating samples vs <= 0 for constant samples.
        is_osc = (u[:, 0, 0] > 0.0).view(-1, 1, 1)
        sign = 1.0 if (t % 2 == 0) else -1.0
        osc_state = torch.full_like(h_t, sign * 2.0)
        return torch.where(is_osc, osc_state, h_t)


class _IdentityDecoder(nn.Module):
    def forward(self, h_t: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return h_t.mean(dim=1)


@pytest.mark.parametrize("t_min,patience", [(2, 1), (2, 2), (3, 2)])
def test_convergence_early_exit(t_min: int, patience: int) -> None:
    """Converged samples halt at T_min + patience - 1 and active_indices slices cleanly."""
    controller = AdaptiveComputationController(
        hidden_dim=8,
        t_min=t_min,
        t_max=8,
        eps_state=1e-2,
        eps_out=1e-2,
        patience=patience,
        default_mode=HaltingMode.CONVERGENCE,
    )
    controller.eval()
    core = _MixedConvergenceCore()
    decoder = _IdentityDecoder()

    # Batch of 4: first 2 samples constant (u <= 0), last 2 oscillating (u > 0).
    h_0 = torch.ones(4, 5, 8)
    u = torch.cat([torch.full((2, 5, 8), -1.0), torch.full((2, 5, 8), 1.0)], dim=0)
    mask = torch.ones(4, 5)

    with torch.no_grad():
        out = controller(core, decoder, h_0, u, mask)

    expected_early = t_min + patience - 1
    assert out.steps_taken[0].item() == expected_early
    assert out.steps_taken[1].item() == expected_early
    assert out.steps_taken[2].item() == 8
    assert out.steps_taken[3].item() == 8

    # Verify active sample slicing actually reduced batch size after early exit!
    assert core.calls[:expected_early] == [4] * expected_early
    assert core.calls[expected_early:] == [2] * (8 - expected_early)


def test_adaptive_compute_differentiation() -> None:
    """Trained on mixed easy/hard inputs, Ponder/Hybrid allocates more steps to hard inputs."""
    torch.manual_seed(123)
    cfg = load_config("configs/cpu_small.yaml")
    cfg.computation.t_min = 2
    cfg.computation.t_max = 6
    cfg.computation.ponder_cdf_threshold = 0.70

    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.PONDER)

    # Synthetic mixed-difficulty batch:
    # - Easy: all-zeros sequence (trivial parity=0) -> encourage fast halting (step 2)
    # - Hard: alternating ones sequence (requires deeper propagation) -> encourage deeper steps
    bsz, seq_len = 16, 12
    easy_x = torch.zeros(bsz // 2, seq_len, dtype=torch.long)
    hard_x = torch.ones(bsz // 2, seq_len, dtype=torch.long)
    inputs = torch.cat([easy_x, hard_x], dim=0)
    mask = torch.ones(bsz, seq_len)
    targets = (inputs.cumsum(dim=1) % 2).long()
    batch = {"inputs": inputs, "attention_mask": mask, "targets": targets, "target_mask": mask}

    # Desired step targets: easy -> 2, hard -> 6.
    target_dist = torch.zeros(bsz, 6)
    target_dist[: bsz // 2, 1] = 1.0   # 0-indexed step 1 == 2 steps
    target_dist[bsz // 2 :, 5] = 1.0   # 0-indexed step 5 == 6 steps

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    model.train()
    for _ in range(45):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        assert out.step_distribution is not None
        task_loss = sum(
            (out.step_distribution[:, t] * F.cross_entropy(
                logits_t.reshape(-1, 2), targets.reshape(-1), reduction="none"
            ).view(bsz, seq_len).mean(dim=1)).mean()
            for t, logits_t in enumerate(out.all_step_logits)
        )
        halt_loss = -(target_dist * torch.log(out.step_distribution.clamp(min=1e-7))).sum(dim=-1).mean()
        (task_loss + 0.5 * halt_loss).backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        eval_out = model(batch)
    easy_steps = float(eval_out.steps_taken[: bsz // 2].float().mean().item())
    hard_steps = float(eval_out.steps_taken[bsz // 2 :].float().mean().item())
    eval_acc = float((eval_out.logits.argmax(dim=-1) == targets).float().mean().item())

    assert hard_steps > easy_steps, f"Expected hard_steps ({hard_steps}) > easy_steps ({easy_steps})"
    assert eval_acc >= 0.85, f"Expected eval_acc >= 0.85, got {eval_acc:.4f}"
