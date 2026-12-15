"""Adaptive Computation Controller: state-convergence, output stability, confidence, and PonderNet halting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class HaltingMode(str, Enum):
    """Supported halting policies for VERA recursive inference and training."""

    FIXED = "fixed"
    CONVERGENCE = "convergence"
    PONDER = "ponder"
    HYBRID = "hybrid"
    CONFIDENCE = "confidence"


def normalize_halting_mode(mode: HaltingMode | str) -> HaltingMode:
    """Normalize HaltingMode enum or string to HaltingMode."""
    if isinstance(mode, HaltingMode):
        return mode
    key = str(mode).lower()
    if key == "confidence_refinement":
        return HaltingMode.CONFIDENCE
    return HaltingMode(key)


def compute_task_budget(
    base_t_max: int,
    seq_len: int | None = None,
    reference_len: int = 16,
    difficulty: float = 1.0,
    min_steps: int = 1,
    max_steps: int | None = None,
) -> int:
    """Compute a task- and sequence-length-scaled recursion budget."""
    budget = float(max(1, int(base_t_max))) * max(0.25, float(difficulty))
    if seq_len is not None and reference_len > 0:
        len_factor = max(1.0, float(seq_len) / float(reference_len))
        budget = budget * len_factor
    resolved = max(int(min_steps), int(math.ceil(budget)))
    if max_steps is not None:
        resolved = min(resolved, max(int(min_steps), int(max_steps)))
    return resolved


@dataclass
class AdaptiveOutput:
    """Unified forward output container carrying adaptive halting diagnostics."""

    logits: Tensor
    all_step_logits: list[Tensor]
    steps_taken: Tensor
    state_residuals: list[Tensor]
    halting_probs: Tensor | None = None
    step_distribution: Tensor | None = None
    output_deltas: list[Tensor] = field(default_factory=list)
    confidence_margins: list[Tensor] = field(default_factory=list)
    output_entropies: list[Tensor] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


class ConvergenceMonitor:
    """Tracks per-sample state-convergence residuals, output stability, confidence, and patience."""

    def __init__(
        self,
        eps_state: float = 0.02,
        eps_out: float = 0.01,
        patience: int = 2,
        eps: float = 1e-6,
    ) -> None:
        self.eps_state = float(eps_state)
        self.eps_out = float(eps_out)
        self.patience = max(1, int(patience))
        self.eps = float(eps)

    def compute_state_residual(
        self,
        h_next: Tensor,
        h_prev: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute r_t = ||h_{t+1} - h_t||_2 / (||h_t||_2 + eps) per sample -> (B,)."""
        return self.compute_intrinsic_residual(h_next - h_prev, h_prev, attention_mask)

    def compute_intrinsic_residual(
        self,
        intrinsic_delta: Tensor,
        h_prev: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute r_t = ||intrinsic_delta||_2 / (||h_t||_2 + eps) per sample -> (B,)."""
        if attention_mask is not None:
            m_exp = attention_mask.to(device=h_prev.device, dtype=h_prev.dtype).unsqueeze(-1)
            diff = (intrinsic_delta * m_exp).flatten(start_dim=1).norm(dim=-1)
            base = (h_prev * m_exp).flatten(start_dim=1).norm(dim=-1) + self.eps
        else:
            diff = intrinsic_delta.flatten(start_dim=1).norm(dim=-1)
            base = h_prev.flatten(start_dim=1).norm(dim=-1) + self.eps
        return diff / base

    def compute_output_delta(
        self,
        logits_next: Tensor,
        logits_prev: Tensor,
        attention_mask: Tensor | None = None,
        is_regression: bool = False,
    ) -> Tensor:
        """Compute KL(p_next || p_prev) (or L2 for regression) per sample -> (B,)."""
        if is_regression or logits_next.shape[-1] == 1:
            return (logits_next - logits_prev).flatten(start_dim=1).norm(dim=-1)

        log_p_next = F.log_softmax(logits_next, dim=-1)
        log_p_prev = F.log_softmax(logits_prev, dim=-1)
        p_next = log_p_next.exp()
        kl_per_pos = (p_next * (log_p_next - log_p_prev)).sum(dim=-1).clamp(min=0.0)

        if kl_per_pos.ndim == 1:
            return kl_per_pos
        if attention_mask is not None:
            m = attention_mask.to(device=kl_per_pos.device, dtype=kl_per_pos.dtype)
            return (kl_per_pos * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        return kl_per_pos.mean(dim=-1)

    @staticmethod
    def compute_confidence_margin(
        logits: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute mean top-1 minus top-2 probability margin per sample -> (B,)."""
        if logits.shape[-1] < 2:
            return torch.zeros(logits.shape[0], dtype=logits.dtype, device=logits.device)
        probs = F.softmax(logits, dim=-1)
        top2 = probs.topk(2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        if margin.ndim == 1:
            return margin
        if attention_mask is not None:
            m = attention_mask.to(device=margin.device, dtype=margin.dtype)
            return (margin * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        return margin.mean(dim=-1)

    @staticmethod
    def compute_normalized_entropy(
        logits: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute mean normalized predictive entropy H(p)/log(C) in [0, 1] -> (B,)."""
        num_classes = int(logits.shape[-1])
        if num_classes < 2:
            return torch.zeros(logits.shape[0], dtype=logits.dtype, device=logits.device)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        norm_ent = (-(probs * log_probs).sum(dim=-1) / math.log(num_classes)).clamp(0.0, 1.0)
        if norm_ent.ndim == 1:
            return norm_ent
        if attention_mask is not None:
            m = attention_mask.to(device=norm_ent.device, dtype=norm_ent.dtype)
            return (norm_ent * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        return norm_ent.mean(dim=-1)

    def update_patience(
        self,
        prev_counts: Tensor,
        state_res: Tensor,
        out_delta: Tensor | None = None,
    ) -> Tensor:
        """Increment consecutive convergence count when both state and output are stable."""
        stable = state_res < self.eps_state
        if out_delta is not None:
            stable = stable & (out_delta < self.eps_out)
        else:
            stable = torch.zeros_like(stable, dtype=torch.bool)
        return torch.where(stable, prev_counts + 1, torch.zeros_like(prev_counts))


class PonderHaltingHead(nn.Module):
    """PonderNet halting head combining h_bar/step_frac (proj) and [r_t, entropy_t] (signal_proj)."""

    def __init__(self, hidden_dim: int, init_bias: float = -1.0) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.proj = nn.Linear(self.hidden_dim + 1, 1)
        self.signal_proj = nn.Linear(2, 1)
        with torch.no_grad():
            self.proj.bias.fill_(float(init_bias))
            self.signal_proj.bias.zero_()

    def forward(
        self,
        h_t: Tensor,
        attention_mask: Tensor | None,
        step_idx: int,
        t_max: int,
        state_residual: Tensor | None = None,
        output_entropy: Tensor | None = None,
    ) -> Tensor:
        """Predict conditional halting probability lambda_t in (0, 1) of shape (B,)."""
        if attention_mask is not None:
            m_exp = attention_mask.to(device=h_t.device, dtype=h_t.dtype).unsqueeze(-1)
            h_bar = (h_t * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1.0)
        else:
            h_bar = h_t.mean(dim=1)

        step_feat = torch.full(
            (h_t.shape[0], 1),
            float(step_idx + 1) / float(max(1, t_max)),
            dtype=h_t.dtype,
            device=h_t.device,
        )
        halt_logit = self.proj(torch.cat([h_bar, step_feat], dim=-1)).squeeze(-1)

        if state_residual is not None or output_entropy is not None:
            r_feat = (
                state_residual.to(device=h_t.device, dtype=h_t.dtype).reshape(-1, 1)
                if state_residual is not None
                else torch.zeros((h_t.shape[0], 1), dtype=h_t.dtype, device=h_t.device)
            )
            e_feat = (
                output_entropy.to(device=h_t.device, dtype=h_t.dtype).reshape(-1, 1)
                if output_entropy is not None
                else torch.zeros((h_t.shape[0], 1), dtype=h_t.dtype, device=h_t.device)
            )
            signals = torch.cat([r_feat, e_feat], dim=-1)
            halt_logit = halt_logit + self.signal_proj(signals).squeeze(-1)

        lam = torch.sigmoid(halt_logit)
        return lam.clamp(min=1e-5, max=1.0 - 1e-5)

    @staticmethod
    def build_step_distribution(halting_probs: Tensor) -> Tensor:
        """Construct p_t = lambda_t * prod_{j<t}(1 - lambda_j) with p_T absorbing remaining mass."""
        if halting_probs.ndim != 2:
            raise ValueError(f"Expected halting_probs shape (B, T), got {tuple(halting_probs.shape)}")
        bsz, t_max = halting_probs.shape
        if t_max == 1:
            return torch.ones(bsz, 1, dtype=halting_probs.dtype, device=halting_probs.device)

        probs: list[Tensor] = []
        rem = torch.ones(bsz, dtype=halting_probs.dtype, device=halting_probs.device)
        for t in range(t_max - 1):
            lam_t = halting_probs[:, t].clamp(min=0.0, max=1.0)
            p_t = rem * lam_t
            probs.append(p_t)
            rem = (rem * (1.0 - lam_t)).clamp(min=0.0)
        probs.append(rem)

        dist = torch.stack(probs, dim=-1).clamp(min=0.0)
        # Re-normalize defensively for exact simplex sum in float32.
        return dist / dist.sum(dim=-1, keepdim=True).clamp(min=1e-8)


class AdaptiveComputationController(nn.Module):
    """Manages fixed, convergence-based, PonderNet, hybrid, and confidence-refinement halting."""

    def __init__(
        self,
        hidden_dim: int,
        t_min: int = 2,
        t_max: int = 6,
        eps_state: float = 0.02,
        eps_out: float = 0.01,
        patience: int = 2,
        ponder_cdf_threshold: float = 0.90,
        confidence_threshold: float = 0.85,
        confidence_margin_threshold: float = 0.70,
        entropy_threshold: float = 0.35,
        default_mode: HaltingMode | str = HaltingMode.HYBRID,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.t_min = max(1, int(t_min))
        self.t_max = max(self.t_min, int(t_max))
        self.ponder_cdf_threshold = float(ponder_cdf_threshold)
        self.confidence_threshold = float(confidence_threshold)
        self.confidence_margin_threshold = float(confidence_margin_threshold)
        self.entropy_threshold = float(entropy_threshold)
        self.default_mode = normalize_halting_mode(default_mode)

        self.halting_head = PonderHaltingHead(self.hidden_dim)
        self.monitor = ConvergenceMonitor(
            eps_state=eps_state,
            eps_out=eps_out,
            patience=patience,
        )

    def resolve_t_max(
        self,
        attention_mask: Tensor | None = None,
        t_max_override: int | None = None,
        difficulty_scale: float | None = None,
        length_scale_base: int | None = None,
        max_budget: int | None = None,
    ) -> int:
        """Resolve effective step budget from override, difficulty, and sequence length."""
        base_t = max(1, int(t_max_override if t_max_override is not None else self.t_max))
        if difficulty_scale is None and length_scale_base is None:
            return base_t
        seq_len: int | None = None
        if length_scale_base is not None and attention_mask is not None:
            seq_len = int(attention_mask.sum(dim=-1).max().item())
        return compute_task_budget(
            base_t_max=base_t,
            seq_len=seq_len,
            reference_len=int(length_scale_base) if length_scale_base is not None else 16,
            difficulty=float(difficulty_scale) if difficulty_scale is not None else 1.0,
            min_steps=min(self.t_min, base_t),
            max_steps=max_budget,
        )

    def _step_core(
        self,
        core: nn.Module,
        h_t: Tensor,
        u: Tensor,
        attention_mask: Tensor | None,
        t: int,
        record_hooks: bool = False,
        ablate_node_id: str | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Step either a V2 core (`step_with_intrinsic`) or a legacy/toy core (`.step`)."""
        if hasattr(core, "step_with_intrinsic"):
            h_next, intrinsic_delta = core.step_with_intrinsic(  # type: ignore[operator]
                h_t,
                u,
                attention_mask,
                t,
                record_hooks=record_hooks,
                ablate_node_id=ablate_node_id,
            )
            res_t = self.monitor.compute_intrinsic_residual(intrinsic_delta, h_t, attention_mask)
            return h_next, res_t

        h_next = core.step(  # type: ignore[operator]
            h_t,
            u,
            attention_mask,
            t,
            record_hooks=record_hooks,
            ablate_node_id=ablate_node_id,
        )
        res_t = self.monitor.compute_state_residual(h_next, h_t, attention_mask)
        return h_next, res_t

    def _confidence_condition(
        self,
        logits: Tensor,
        res_t: Tensor,
        d_out: Tensor | None,
        attention_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate CONFIDENCE_REFINEMENT halting criterion: confidence AND r_t < eps_state."""
        margin = self.monitor.compute_confidence_margin(logits, attention_mask)
        entropy = self.monitor.compute_normalized_entropy(logits, attention_mask)
        if logits.shape[-1] >= 2:
            conf_ok = (margin >= self.confidence_margin_threshold) | (
                entropy <= self.entropy_threshold
            )
        elif d_out is not None:
            conf_ok = d_out < self.monitor.eps_out
        else:
            conf_ok = torch.zeros_like(res_t, dtype=torch.bool)
        stable = conf_ok & (res_t < self.monitor.eps_state)
        return stable, margin, entropy

    def forward(
        self,
        core: nn.Module,
        decoder: nn.Module,
        h_0: Tensor,
        u: Tensor,
        attention_mask: Tensor | None,
        t_max_override: int | None = None,
        halting_mode: HaltingMode | str | None = None,
        decode_all_steps: bool = False,
        record_hooks: bool = False,
        ablate_node_id: str | None = None,
        difficulty_scale: float | None = None,
        length_scale_base: int | None = None,
        max_budget: int | None = None,
    ) -> AdaptiveOutput:
        """Execute recursive steps under the selected halting policy."""
        mode = (
            normalize_halting_mode(halting_mode)
            if halting_mode is not None
            else self.default_mode
        )
        t_max = self.resolve_t_max(
            attention_mask=attention_mask,
            t_max_override=t_max_override,
            difficulty_scale=difficulty_scale,
            length_scale_base=length_scale_base,
            max_budget=max_budget,
        )
        t_min = min(self.t_min, t_max)
        bsz = h_0.shape[0]
        device = h_0.device

        # 1. Fixed baseline mode (fast selective decoding when decode_all_steps=False).
        if mode == HaltingMode.FIXED:
            h_t = h_0
            states: list[Tensor] = []
            residuals: list[Tensor] = []
            for t in range(t_max):
                h_next, res_t = self._step_core(
                    core,
                    h_t,
                    u,
                    attention_mask,
                    t,
                    record_hooks=record_hooks,
                    ablate_node_id=ablate_node_id,
                )
                residuals.append(res_t)
                states.append(h_next)
                h_t = h_next

            if decode_all_steps:
                all_step_logits = [decoder(h_s, attention_mask=attention_mask) for h_s in states]
                final_logits = all_step_logits[-1]
            else:
                final_logits = decoder(states[-1], attention_mask=attention_mask)
                all_step_logits = [final_logits]

            steps_taken = torch.full((bsz,), t_max, dtype=torch.long, device=device)
            return AdaptiveOutput(
                logits=final_logits,
                all_step_logits=all_step_logits,
                steps_taken=steps_taken,
                state_residuals=residuals,
                halting_probs=None,
                step_distribution=None,
                output_deltas=[],
            )

        # 2. PonderNet / Hybrid training pass: unroll T_max steps to train all halting probs.
        if self.training and mode in {HaltingMode.PONDER, HaltingMode.HYBRID}:
            h_t = h_0
            all_step_logits: list[Tensor] = []
            residuals = []
            output_deltas: list[Tensor] = []
            confidence_margins: list[Tensor] = []
            output_entropies: list[Tensor] = []
            lam_list: list[Tensor] = []
            prev_logits: Tensor | None = None

            for t in range(t_max):
                h_next, res_t = self._step_core(
                    core,
                    h_t,
                    u,
                    attention_mask,
                    t,
                    record_hooks=record_hooks,
                    ablate_node_id=ablate_node_id,
                )
                logits_t = decoder(h_next, attention_mask=attention_mask)
                if prev_logits is not None:
                    output_deltas.append(
                        self.monitor.compute_output_delta(logits_t, prev_logits, attention_mask)
                    )
                margin_t = self.monitor.compute_confidence_margin(logits_t, attention_mask)
                entropy_t = self.monitor.compute_normalized_entropy(logits_t, attention_mask)
                lam_raw = self.halting_head(
                    h_next,
                    attention_mask,
                    step_idx=t,
                    t_max=t_max,
                    state_residual=res_t.detach(),
                    output_entropy=entropy_t.detach(),
                )
                lam_eff = torch.zeros_like(lam_raw) if (t + 1) < t_min else lam_raw

                residuals.append(res_t)
                confidence_margins.append(margin_t)
                output_entropies.append(entropy_t)
                all_step_logits.append(logits_t)
                lam_list.append(lam_eff)
                prev_logits = logits_t
                h_t = h_next

            halting_probs = torch.stack(lam_list, dim=-1)  # (B, T_max)
            step_dist = PonderHaltingHead.build_step_distribution(halting_probs)  # (B, T_max)

            step_indices = torch.arange(1, t_max + 1, dtype=step_dist.dtype, device=device)
            expected_steps = (step_dist * step_indices.unsqueeze(0)).sum(dim=-1).clamp(
                min=float(t_min), max=float(t_max)
            )

            stacked_logits = torch.stack(all_step_logits, dim=1)  # (B, T_max, ...)
            weight_shape = (bsz, t_max) + (1,) * (stacked_logits.ndim - 2)
            weighted_logits = (stacked_logits * step_dist.view(weight_shape)).sum(dim=1)

            return AdaptiveOutput(
                logits=weighted_logits,
                all_step_logits=all_step_logits,
                steps_taken=expected_steps,
                state_residuals=residuals,
                halting_probs=halting_probs,
                step_distribution=step_dist,
                output_deltas=output_deltas,
                confidence_margins=confidence_margins,
                output_entropies=output_entropies,
            )

        # 3. CONVERGENCE / CONFIDENCE training pass: unroll full T_max for multi-step supervision.
        if self.training and mode in {HaltingMode.CONVERGENCE, HaltingMode.CONFIDENCE}:
            h_t = h_0
            all_step_logits = []
            residuals = []
            output_deltas = []
            confidence_margins = []
            output_entropies = []
            prev_logits = None
            patience_counts = torch.zeros(bsz, dtype=torch.long, device=device)
            conf_patience_counts = torch.zeros(bsz, dtype=torch.long, device=device)
            monitored_steps = torch.full((bsz,), t_max, dtype=torch.long, device=device)
            halted_monitor = torch.zeros(bsz, dtype=torch.bool, device=device)

            for t in range(t_max):
                h_next, res_t = self._step_core(
                    core,
                    h_t,
                    u,
                    attention_mask,
                    t,
                    record_hooks=record_hooks,
                    ablate_node_id=ablate_node_id,
                )
                logits_t = decoder(h_next, attention_mask=attention_mask)
                d_out: Tensor | None = None
                if prev_logits is not None:
                    d_out = self.monitor.compute_output_delta(
                        logits_t, prev_logits, attention_mask
                    )
                    output_deltas.append(d_out)

                with torch.no_grad():
                    conf_stable, margin_t, entropy_t = self._confidence_condition(
                        logits_t, res_t, d_out, attention_mask
                    )
                    if (t + 1) >= t_min:
                        patience_counts = self.monitor.update_patience(
                            patience_counts, res_t, d_out
                        )
                        conf_patience_counts = torch.where(
                            conf_stable,
                            conf_patience_counts + 1,
                            torch.zeros_like(conf_patience_counts),
                        )
                        if mode == HaltingMode.CONVERGENCE:
                            would_halt = patience_counts >= self.monitor.patience
                        else:
                            would_halt = conf_patience_counts >= self.monitor.patience
                        newly_halted = would_halt & (~halted_monitor)
                        monitored_steps = torch.where(
                            newly_halted,
                            torch.full_like(monitored_steps, t + 1),
                            monitored_steps,
                        )
                        halted_monitor = halted_monitor | newly_halted

                residuals.append(res_t)
                confidence_margins.append(margin_t)
                output_entropies.append(entropy_t)
                all_step_logits.append(logits_t)
                prev_logits = logits_t
                h_t = h_next

            return AdaptiveOutput(
                logits=all_step_logits[-1],
                all_step_logits=all_step_logits,
                steps_taken=monitored_steps,
                state_residuals=residuals,
                halting_probs=None,
                step_distribution=None,
                output_deltas=output_deltas,
                confidence_margins=confidence_margins,
                output_entropies=output_entropies,
            )

        # 4. Dynamic early-exit inference with active sample slicing.
        active_mask = torch.ones(bsz, dtype=torch.bool, device=device)
        h_active = h_0
        u_active = u
        mask_active = attention_mask
        patience_active = torch.zeros(bsz, dtype=torch.long, device=device)
        conf_patience_active = torch.zeros(bsz, dtype=torch.long, device=device)
        prev_logits_active: Tensor | None = None
        rem_active = torch.ones(bsz, dtype=h_0.dtype, device=device)
        cdf_active = torch.zeros(bsz, dtype=h_0.dtype, device=device)

        final_logits: Tensor | None = None
        steps_taken = torch.full((bsz,), t_max, dtype=torch.long, device=device)
        halting_probs_mat = torch.zeros(bsz, t_max, dtype=h_0.dtype, device=device)
        step_dist_mat = torch.zeros(bsz, t_max, dtype=h_0.dtype, device=device)

        residuals = []
        output_deltas = []
        confidence_margins = []
        output_entropies = []
        all_step_logits = []

        for t in range(t_max):
            active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                break

            h_next_active, res_active = self._step_core(
                core,
                h_active,
                u_active,
                mask_active,
                t,
                record_hooks=record_hooks,
                ablate_node_id=ablate_node_id,
            )
            res_full = torch.zeros(bsz, dtype=res_active.dtype, device=device)
            res_full = res_full.index_copy(0, active_idx, res_active)
            residuals.append(res_full)

            logits_active = decoder(h_next_active, attention_mask=mask_active)
            if final_logits is None:
                final_logits = logits_active.new_zeros((bsz, *logits_active.shape[1:]))
            final_logits = final_logits.index_copy(0, active_idx, logits_active)

            if decode_all_steps:
                step_full = final_logits.clone()
                all_step_logits.append(step_full)

            d_out_active: Tensor | None = None
            if prev_logits_active is not None:
                d_out_active = self.monitor.compute_output_delta(
                    logits_active, prev_logits_active, mask_active
                )
                d_out_full = torch.zeros(bsz, dtype=d_out_active.dtype, device=device)
                d_out_full = d_out_full.index_copy(0, active_idx, d_out_active)
                output_deltas.append(d_out_full)

            conf_stable_active, margin_active, entropy_active = self._confidence_condition(
                logits_active, res_active, d_out_active, mask_active
            )
            margin_full = torch.zeros(bsz, dtype=margin_active.dtype, device=device)
            margin_full = margin_full.index_copy(0, active_idx, margin_active)
            confidence_margins.append(margin_full)

            entropy_full = torch.zeros(bsz, dtype=entropy_active.dtype, device=device)
            entropy_full = entropy_full.index_copy(0, active_idx, entropy_active)
            output_entropies.append(entropy_full)

            if (t + 1) >= t_min:
                patience_active = self.monitor.update_patience(
                    patience_active, res_active, d_out_active
                )
                conf_patience_active = torch.where(
                    conf_stable_active,
                    conf_patience_active + 1,
                    torch.zeros_like(conf_patience_active),
                )

            lam_raw = self.halting_head(
                h_next_active,
                mask_active,
                step_idx=t,
                t_max=t_max,
                state_residual=res_active.detach(),
                output_entropy=entropy_active.detach(),
            )
            lam_eff = torch.zeros_like(lam_raw) if (t + 1) < t_min else lam_raw
            halting_probs_mat[active_idx, t] = lam_eff.detach()

            if (t + 1) == t_max:
                p_t_active = rem_active
                halt_now_active = torch.ones_like(active_idx, dtype=torch.bool)
            else:
                p_t_active = rem_active * lam_eff
                rem_active = (rem_active * (1.0 - lam_eff)).clamp(min=0.0)
                cdf_active = cdf_active + p_t_active

                if (t + 1) < t_min:
                    halt_now_active = torch.zeros_like(active_idx, dtype=torch.bool)
                elif mode == HaltingMode.CONVERGENCE:
                    halt_now_active = patience_active >= self.monitor.patience
                elif mode == HaltingMode.CONFIDENCE:
                    halt_now_active = conf_patience_active >= self.monitor.patience
                elif mode == HaltingMode.PONDER:
                    halt_now_active = (cdf_active >= self.ponder_cdf_threshold) | (
                        lam_eff >= self.confidence_threshold
                    )
                else:  # HaltingMode.HYBRID
                    halt_now_active = (
                        (patience_active >= self.monitor.patience)
                        | (cdf_active >= self.ponder_cdf_threshold)
                        | (lam_eff >= self.confidence_threshold)
                    )

            # Absorb remaining mass on samples halting at step t so each row sums to 1.
            assigned_p = torch.where(
                halt_now_active,
                (1.0 - step_dist_mat[active_idx].sum(dim=-1)).clamp(min=0.0),
                p_t_active,
            )
            step_dist_mat[active_idx, t] = assigned_p.detach()

            halted_idx = active_idx[halt_now_active]
            if halted_idx.numel() > 0:
                steps_taken[halted_idx] = t + 1
                active_mask[halted_idx] = False

            keep = ~halt_now_active
            if not keep.any():
                break
            h_active = h_next_active[keep]
            u_active = u_active[keep]
            mask_active = mask_active[keep] if mask_active is not None else None
            patience_active = patience_active[keep]
            conf_patience_active = conf_patience_active[keep]
            prev_logits_active = logits_active[keep]
            rem_active = rem_active[keep]
            cdf_active = cdf_active[keep]

        assert final_logits is not None
        if not decode_all_steps:
            all_step_logits = [final_logits]

        step_dist_mat = step_dist_mat / step_dist_mat.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        return AdaptiveOutput(
            logits=final_logits,
            all_step_logits=all_step_logits,
            steps_taken=steps_taken,
            state_residuals=residuals,
            halting_probs=halting_probs_mat if mode in {HaltingMode.PONDER, HaltingMode.HYBRID} else None,
            step_distribution=step_dist_mat if mode in {HaltingMode.PONDER, HaltingMode.HYBRID} else None,
            output_deltas=output_deltas,
            confidence_margins=confidence_margins,
            output_entropies=output_entropies,
        )
