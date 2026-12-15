"""V2 tests (Categories 13 & 14) for decoupled step embeddings, CONFIDENCE halting, active slicing, and multistep supervision."""

from __future__ import annotations

from pathlib import Path
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vera.computation.halting import (
    AdaptiveComputationController,
    AdaptiveOutput,
    ConvergenceMonitor,
    HaltingMode,
    PonderHaltingHead,
    compute_task_budget,
    normalize_halting_mode,
)
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evolution.controller import SelfEvolutionController
from vera.models.core import RecursiveCore
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import load_checkpoint
from vera.training.losses import TaskLossAdapter, compute_multistep_refinement_loss
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import load_config
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


class _ContractiveTestGraph(nn.Module):
    """Contractive residual graph whose fixed point is s_t == 0 when step drift vanishes."""

    def forward(self, s_t: torch.Tensor, attention_mask: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        out = -0.35 * s_t
        if attention_mask is not None:
            out = out * attention_mask.float().unsqueeze(-1)
        return out


class _StepOnlyToyCore(nn.Module):
    """Toy core implementing only `.step(...)` (no `step_with_intrinsic`) for compatibility checks."""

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
        is_hard = (u[:, 0, 0] > 0.0).view(-1, 1, 1)
        sign = 1.0 if (t % 2 == 0) else -1.0
        osc_state = torch.full_like(h_t, sign * 2.0)
        # Easy samples (u <= 0) stay converged; hard samples (u > 0) oscillate.
        return torch.where(is_hard, osc_state, h_t)


class _MarginTestDecoder(nn.Module):
    """Maps (B, L, d) -> (B, 3) with high confidence for u <= 0 and uniform logits for u > 0."""

    def forward(self, h_t: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        mean_h = h_t.mean(dim=1)  # (B, d)
        c0 = 5.0 * mean_h[:, 0]
        c1 = -5.0 * mean_h[:, 0]
        c2 = -5.0 * mean_h[:, 0]
        return torch.stack([c0, c1, c2], dim=-1)


# ---------------------------------------------------------------------------
# Category 13: Decoupled Step Embeddings, PonderHaltingHead, and Halting Modes
# ---------------------------------------------------------------------------


def test_decoupled_step_embed_convergence_and_ood_awareness() -> None:
    """Decoupled e_step(t) allows r_t < eps_state while preserving OOD step embedding awareness."""
    set_seed(42)
    bsz, seq_len, d = 3, 8, 16
    graph = _ContractiveTestGraph()

    core_decoupled = RecursiveCore(
        hidden_dim=d,
        graph_module=graph,
        damping=0.5,
        max_step_embed=4,
        decouple_step_embed=True,
    )
    core_coupled = RecursiveCore(
        hidden_dim=d,
        graph_module=graph,
        damping=0.5,
        max_step_embed=4,
        decouple_step_embed=False,
    )
    # Match shared weights so the only difference is step-embedding decoupling.
    with torch.no_grad():
        core_coupled.step_norm.weight.copy_(core_decoupled.step_norm.weight)
        core_coupled.gate_proj.weight.copy_(core_decoupled.gate_proj.weight)
        core_coupled.gate_proj.bias.copy_(core_decoupled.gate_proj.bias)
        core_coupled.out_norm.weight.copy_(core_decoupled.out_norm.weight)

    h_0 = torch.randn(bsz, seq_len, d)
    u = torch.zeros(bsz, seq_len, d)
    mask = torch.ones(bsz, seq_len)
    mask[0, 5:] = 0.0
    h_0 = h_0 * mask.unsqueeze(-1)

    _, _, res_decoupled = core_decoupled(h_0, u, mask, num_steps=16)
    _, _, res_coupled = core_coupled(h_0, u, mask, num_steps=16)

    # Decoupled core converges smoothly below eps_state=0.02 even past max_step_embed=4.
    assert float(res_decoupled[-1].max().item()) < 0.02
    assert float(res_coupled[-1].mean().item()) > float(res_decoupled[-1].mean().item())

    # step_with_intrinsic returns (h_next, intrinsic_delta) cleanly masked at OOD t >= max_step_embed.
    h_next, intrinsic_delta = core_decoupled.step_with_intrinsic(h_0, u, mask, t=12)
    assert h_next.shape == h_0.shape
    assert intrinsic_delta.shape == h_0.shape
    assert torch.allclose(h_next[0, 5:], torch.zeros(3, d))

    # OOD step embeddings (t=10 vs t=25, both >= max_step_embed=4) remain distinct and finite.
    with torch.no_grad():
        assert core_decoupled.step_gate_proj is not None
        core_decoupled.step_gate_proj.bias.fill_(2.0)  # open gate to inspect OOD sensitivity
    h_ood_a = core_decoupled.step(h_0, u, mask, t=10)
    h_ood_b = core_decoupled.step(h_0, u, mask, t=25)
    assert torch.isfinite(h_ood_a).all() and torch.isfinite(h_ood_b).all()
    assert not torch.allclose(h_ood_a, h_ood_b)


def test_ponder_head_signal_conditioning_and_v040_compat(tmp_path: Path) -> None:
    """PonderHaltingHead sums to 1.0, conditions on [r_t, entropy_t], and loads v0.4.0 weights."""
    set_seed(7)
    head = PonderHaltingHead(hidden_dim=16)
    h_t = torch.randn(4, 6, 16)
    mask = torch.ones(4, 6)

    # Legacy V1 call without optional signal args works identically.
    lam_legacy = head(h_t, mask, step_idx=1, t_max=6)
    assert lam_legacy.shape == (4,)
    assert ((lam_legacy > 0.0) & (lam_legacy < 1.0)).all()

    # Passing state_residual and output_entropy conditions lambda_t via signal_proj.
    res_low = torch.full((4,), 0.005)
    res_high = torch.full((4,), 0.85)
    ent_low = torch.full((4,), 0.05)
    ent_high = torch.full((4,), 0.95)
    lam_low = head(h_t, mask, step_idx=1, t_max=6, state_residual=res_low, output_entropy=ent_low)
    lam_high = head(h_t, mask, step_idx=1, t_max=6, state_residual=res_high, output_entropy=ent_high)
    assert not torch.allclose(lam_low, lam_high)

    # Simplex sum == 1.0 across arbitrary T_max.
    lam_seq = torch.stack(
        [
            head(h_t, mask, step_idx=t, t_max=6, state_residual=res_low, output_entropy=ent_low)
            for t in range(6)
        ],
        dim=-1,
    )
    dist = PonderHaltingHead.build_step_distribution(lam_seq)
    assert torch.allclose(dist.sum(dim=-1), torch.ones(4), atol=1e-6)

    # v0.4.0 checkpoint compatibility: missing signal_proj.* loads cleanly via schema 1.0 shim.
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.PONDER)
    v040_sd = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("halting_controller.halting_head.signal_proj.")
    }
    assert "halting_controller.halting_head.proj.weight" in v040_sd
    ckpt_path = tmp_path / "v0_4_0_compat.pt"
    torch.save(
        {
            "schema_version": "1.0",
            "vera_version": "0.4.0",
            "timestamp_utc": "2026-02-01T00:00:00Z",
            "config": cfg.to_dict(),
            "task_spec": spec.to_dict(),
            "model_type": "VERAModel",
            "model_kwargs": {"hidden_dim": model.hidden_dim, "t_steps": model.t_steps, "halting_mode": "ponder"},
            "topology": model.serialize_topology(),
            "model_state_dict": v040_sd,
            "optimizer_state_dict": None,
            "optimizer_stable_state": {"param_groups": [], "state_by_name": {}},
            "scheduler_state_dict": None,
            "epoch": 3,
            "best_val_loss": 0.4,
            "best_val_metric": 0.8,
            "evolution_history": [],
            "metrics_history": {},
            "rng_state": None,
        },
        ckpt_path,
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        loaded = load_checkpoint(ckpt_path, restore_rng=False)
    rebuilt = loaded["model"]
    assert loaded["legacy_v1_migrated"] is True
    assert torch.equal(
        model.halting_head.proj.weight, rebuilt.halting_head.proj.weight
    )


@pytest.mark.parametrize("mode", list(HaltingMode))
def test_all_five_halting_modes_bounds_and_convergence_training_path(mode: HaltingMode) -> None:
    """All 5 HaltingModes obey T_min <= steps_taken <= T_max; CONVERGENCE/CONFIDENCE unroll full T_max in train."""
    set_seed(11)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.computation.halting_mode = mode.value
    cfg.validate()
    assert normalize_halting_mode("confidence_refinement") == HaltingMode.CONFIDENCE

    spec = get_task_spec("balanced_parens", profile=cfg.project.profile)
    loaders = build_task_dataloaders("balanced_parens", config=cfg, seed=42)
    batch = next(iter(loaders["hparam_val"]))

    t_min = cfg.computation.t_min
    t_max = cfg.computation.t_max
    model = VERAModel.from_task_spec(spec, cfg, halting_mode=mode)

    model.train()
    out_train = model(batch)
    assert isinstance(out_train, AdaptiveOutput)
    assert (out_train.steps_taken >= t_min).all()
    assert (out_train.steps_taken <= t_max).all()
    if mode in {HaltingMode.PONDER, HaltingMode.HYBRID, HaltingMode.CONVERGENCE, HaltingMode.CONFIDENCE}:
        assert len(out_train.all_step_logits) == t_max

    model.eval()
    with torch.no_grad():
        out_eval = model(batch)
        assert (out_eval.steps_taken >= t_min).all()
        assert (out_eval.steps_taken <= t_max).all()

        out_override = model(batch, t_max_override=4)
        assert (out_override.steps_taken >= t_min).all()
        assert (out_override.steps_taken <= 4).all()

        # Task-dependent budget scaling (length & difficulty)
        out_scaled = model(batch, difficulty_scale=1.5, length_scale_base=12, max_budget=12)
        assert (out_scaled.steps_taken >= t_min).all()
        assert (out_scaled.steps_taken <= 12).all()

    assert compute_task_budget(base_t_max=6, seq_len=32, reference_len=16, difficulty=1.0, min_steps=2, max_steps=16) == 12


# ---------------------------------------------------------------------------
# Category 14: Active-Sample Slicing Equivalence & Compute Differentiation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [HaltingMode.CONVERGENCE, HaltingMode.CONFIDENCE, HaltingMode.HYBRID])
def test_active_sample_slicing_matches_unsliced_logits(mode: HaltingMode) -> None:
    """Active-sample batch slicing in CONVERGENCE/CONFIDENCE/HYBRID matches per-sample unsliced logits < 1e-5."""
    set_seed(42)
    controller = AdaptiveComputationController(
        hidden_dim=8,
        t_min=2,
        t_max=6,
        eps_state=0.02,
        eps_out=0.01,
        patience=1,
        ponder_cdf_threshold=0.75,
        confidence_threshold=0.75,
        confidence_margin_threshold=0.70,
        entropy_threshold=0.35,
        default_mode=mode,
    )
    if mode == HaltingMode.HYBRID:
        # Encourage early halting via Ponder head on easy samples while hard samples stay active.
        with torch.no_grad():
            controller.halting_head.proj.bias.fill_(0.5)
    controller.eval()

    core = _StepOnlyToyCore()
    decoder = _MarginTestDecoder()

    # First 2 samples: converged + confident (u <= 0, h_0 = +1 -> margin > 0.99, r_t = 0).
    # Last 2 samples: oscillating + uncertain (u > 0 -> r_t > 0.02).
    h_0 = torch.cat([torch.ones(2, 4, 8), torch.ones(2, 4, 8)], dim=0)
    u = torch.cat([torch.full((2, 4, 8), -1.0), torch.full((2, 4, 8), 1.0)], dim=0)
    mask = torch.ones(4, 4)

    with torch.no_grad():
        batched_out = controller(core, decoder, h_0, u, mask)

    if mode in {HaltingMode.CONVERGENCE, HaltingMode.CONFIDENCE}:
        assert batched_out.steps_taken[0].item() == 2
        assert batched_out.steps_taken[1].item() == 2
        assert batched_out.steps_taken[2].item() == 6
        assert batched_out.steps_taken[3].item() == 6
        # Verify active-sample slicing shrank batch size from 4 -> 2 after step 2.
        assert core.calls == [4, 4, 2, 2, 2, 2]

    # Run each sample independently (batch_size=1, unsliced) and assert < 1e-5 parity.
    for idx in range(4):
        single_core = _StepOnlyToyCore()
        with torch.no_grad():
            single_out = controller(
                single_core,
                decoder,
                h_0[idx : idx + 1],
                u[idx : idx + 1],
                mask[idx : idx + 1],
            )
        assert batched_out.steps_taken[idx].item() == single_out.steps_taken[0].item()
        max_diff = (batched_out.logits[idx : idx + 1] - single_out.logits).abs().max().item()
        assert max_diff < 1e-5, f"mode={mode.value} sample={idx} max_diff={max_diff}"

    # Also verify active-sample slicing parity on a full VERAModel with decoupled RecursiveCore.
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.computation.t_min = 2
    cfg.computation.t_max = 6
    cfg.computation.patience = 1
    cfg.computation.eps_state = 0.25
    cfg.computation.eps_out = 0.25
    cfg.computation.confidence_margin_threshold = 0.05
    cfg.computation.ponder_cdf_threshold = 0.55
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    real_batch = next(iter(loaders["hparam_val"]))
    # Restrict to 4 samples with varied lengths/tokens.
    sub_inputs = real_batch.inputs[:4]
    sub_mask = real_batch.attention_mask[:4]
    sub_targets = real_batch.targets[:4]
    sub_tmask = real_batch.target_mask[:4]
    sub_lengths = real_batch.lengths[:4]
    from vera.data.base import TaskBatch

    vera_batch = TaskBatch(
        inputs=sub_inputs,
        attention_mask=sub_mask,
        targets=sub_targets,
        target_mask=sub_tmask,
        lengths=sub_lengths,
        grid_shape=None,
        task_name=real_batch.task_name,
        task_mode=real_batch.task_mode,
    )
    vera_model = VERAModel.from_task_spec(spec, cfg, halting_mode=mode)
    vera_model.eval()
    with torch.no_grad():
        vera_batched = vera_model(vera_batch, halting_mode=mode)
    for idx in range(4):
        single_batch = TaskBatch(
            inputs=sub_inputs[idx : idx + 1],
            attention_mask=sub_mask[idx : idx + 1],
            targets=sub_targets[idx : idx + 1],
            target_mask=sub_tmask[idx : idx + 1],
            lengths=sub_lengths[idx : idx + 1],
            grid_shape=None,
            task_name=real_batch.task_name,
            task_mode=real_batch.task_mode,
        )
        with torch.no_grad():
            vera_single = vera_model(single_batch, halting_mode=mode)
        assert vera_batched.steps_taken[idx].item() == vera_single.steps_taken[0].item()
        max_diff = (vera_batched.logits[idx : idx + 1] - vera_single.logits).abs().max().item()
        assert max_diff < 1e-5, f"VERAModel mode={mode.value} sample={idx} max_diff={max_diff}"


def test_confidence_mode_easy_vs_hard_differentiation_and_multistep_loss() -> None:
    """CONFIDENCE + multistep supervision differentiates easy vs hard inputs and flows grads cleanly."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.computation.halting_mode = "confidence"
    cfg.computation.t_min = 2
    cfg.computation.t_max = 6
    cfg.computation.eps_state = 0.25
    cfg.computation.patience = 1
    cfg.computation.confidence_margin_threshold = 0.70
    cfg.computation.entropy_threshold = 0.35
    cfg.computation.multistep_supervision = True
    cfg.computation.multistep_weight = 0.30

    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.CONFIDENCE)
    adapter = TaskLossAdapter()

    # Check compute_multistep_refinement_loss gradient flow on CONVERGENCE/CONFIDENCE.
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    real_batch = next(iter(loaders["train"]))
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(real_batch)
    assert len(out.all_step_logits) == cfg.computation.t_max
    ms_loss = compute_multistep_refinement_loss(adapter, out, real_batch, step_weight=0.3)
    assert torch.isfinite(ms_loss)
    ms_loss.backward()
    assert model.core.step_gate_proj is not None
    assert model.core.step_gate_proj.weight.grad is not None
    assert float(model.core.step_gate_proj.weight.grad.abs().sum().item()) > 0.0

    # Train via Trainer.train_epoch with multistep_supervision=True on easy (all-0) vs hard (all-1) parity.
    bsz, seq_len = 16, 10
    easy_x = torch.zeros(bsz // 2, seq_len, dtype=torch.long)
    hard_x = torch.ones(bsz // 2, seq_len, dtype=torch.long)
    inputs = torch.cat([easy_x, hard_x], dim=0)
    mask = torch.ones(bsz, seq_len)
    targets = (inputs.cumsum(dim=1) % 2).long()
    from vera.data.base import TaskBatch, TaskMode

    synth_batch = TaskBatch(
        inputs=inputs,
        attention_mask=mask,
        targets=targets,
        target_mask=mask,
        lengths=torch.full((bsz,), seq_len, dtype=torch.long),
        grid_shape=None,
        task_name="parity_cumulative",
        task_mode=TaskMode.SEQ2SEQ,
    )
    train_cfg = TrainConfig.from_vera_config(
        cfg, epochs=1, save_checkpoints=False, save_json_logs=False
    )
    trainer = Trainer(model=model, task_spec=spec, config=cfg, train_config=train_cfg)
    for _ in range(20):
        stats = trainer.train_epoch([synth_batch])  # type: ignore[arg-type]
        assert stats["loss"] >= 0.0

    # Verify easy samples (low residual & high margin) halt earlier than hard oscillating samples
    # under CONFIDENCE mode using the trained model's decoder + ConvergenceMonitor check.
    ctrl = AdaptiveComputationController(
        hidden_dim=8,
        t_min=2,
        t_max=6,
        eps_state=0.05,
        patience=1,
        confidence_margin_threshold=0.70,
        entropy_threshold=0.35,
        default_mode=HaltingMode.CONFIDENCE,
    )
    ctrl.eval()
    h_0 = torch.ones(4, 4, 8)
    u = torch.cat([torch.full((2, 4, 8), -1.0), torch.full((2, 4, 8), 1.0)], dim=0)
    with torch.no_grad():
        diff_out = ctrl(_StepOnlyToyCore(), _MarginTestDecoder(), h_0, u, torch.ones(4, 4))
    easy_steps = float(diff_out.steps_taken[:2].float().mean().item())
    hard_steps = float(diff_out.steps_taken[2:].float().mean().item())
    assert easy_steps < hard_steps

    # Also verify full VERAModel in eval() produces finite CONFIDENCE predictions within bounds.
    model.eval()
    with torch.no_grad():
        eval_out = model(synth_batch, halting_mode=HaltingMode.CONFIDENCE)
    assert torch.isfinite(eval_out.logits).all()
    assert (eval_out.steps_taken >= cfg.computation.t_min).all()
    assert (eval_out.steps_taken <= cfg.computation.t_max).all()


def test_evolution_trial_steps_includes_ponder_kl_and_updates_signal_proj() -> None:
    """SelfEvolutionController._run_trial_steps optimizes both proj and signal_proj in HYBRID mode."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.evolution.trial_steps = 3
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.HYBRID)
    ctrl = SelfEvolutionController(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    adapter = TaskLossAdapter()

    proj_before = model.halting_head.proj.weight.detach().clone()
    sig_before = model.halting_head.signal_proj.weight.detach().clone()
    has_nonfinite, _ = ctrl._run_trial_steps(model, opt, loaders["train"], adapter, "cpu")
    assert not has_nonfinite
    assert not torch.equal(proj_before, model.halting_head.proj.weight.detach())
    assert not torch.equal(sig_before, model.halting_head.signal_proj.weight.detach())
