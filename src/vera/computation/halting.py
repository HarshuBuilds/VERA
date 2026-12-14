"""Adaptive Computation Controller: state-convergence, output stability, and PonderNet halting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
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


def normalize_halting_mode(mode: HaltingMode | str) -> HaltingMode:
    """Normalize HaltingMode enum or string to HaltingMode."""
    if isinstance(mode, HaltingMode):
        return mode
    return HaltingMode(str(mode).lower())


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

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


class ConvergenceMonitor:
    """Tracks per-sample state-convergence residuals, output stability, and patience."""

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
        if attention_mask is not None:
            m_exp = attention_mask.float().unsqueeze(-1)
            diff = ((h_next - h_prev) * m_exp).flatten(start_dim=1).norm(dim=-1)
            base = (h_prev * m_exp).flatten(start_dim=1).norm(dim=-1) + self.eps
        else:
            diff = (h_next - h_prev).flatten(start_dim=1).norm(dim=-1)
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
    """Lightweight PonderNet halting head: Linear(d + 1, 1) -> Sigmoid predicting lambda_t."""

    def __init__(self, hidden_dim: int, init_bias: float = -1.0) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.proj = nn.Linear(self.hidden_dim + 1, 1)
        with torch.no_grad():
            self.proj.bias.fill_(float(init_bias))

    def forward(
        self,
        h_t: Tensor,
        attention_mask: Tensor | None,
        step_idx: int,
        t_max: int,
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
        lam = torch.sigmoid(self.proj(torch.cat([h_bar, step_feat], dim=-1))).squeeze(-1)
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
    """Manages fixed, convergence-based, PonderNet, and hybrid adaptive recursion."""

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
        default_mode: HaltingMode | str = HaltingMode.HYBRID,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.t_min = max(1, int(t_min))
        self.t_max = max(self.t_min, int(t_max))
        self.ponder_cdf_threshold = float(ponder_cdf_threshold)
        self.confidence_threshold = float(confidence_threshold)
        self.default_mode = normalize_halting_mode(default_mode)

        self.halting_head = PonderHaltingHead(self.hidden_dim)
        self.monitor = ConvergenceMonitor(
            eps_state=eps_state,
            eps_out=eps_out,
            patience=patience,
        )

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
    ) -> AdaptiveOutput:
        """Execute recursive steps under the selected halting policy."""
        mode = (
            normalize_halting_mode(halting_mode)
            if halting_mode is not None
            else self.default_mode
        )
        t_max = max(1, int(t_max_override if t_max_override is not None else self.t_max))
        t_min = min(self.t_min, t_max)
        bsz = h_0.shape[0]
        device = h_0.device

        # 1. Fixed baseline mode (fast selective decoding when decode_all_steps=False).
        if mode == HaltingMode.FIXED:
            h_t = h_0
            states: list[Tensor] = []
            residuals: list[Tensor] = []
            for t in range(t_max):
                h_next = core.step(  # type: ignore[operator]
                    h_t,
                    u,
                    attention_mask,
                    t,
                    record_hooks=record_hooks,
                    ablate_node_id=ablate_node_id,
                )
                residuals.append(self.monitor.compute_state_residual(h_next, h_t, attention_mask))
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
            lam_list: list[Tensor] = []
            prev_logits: Tensor | None = None

            for t in range(t_max):
                h_next = core.step(  # type: ignore[operator]
                    h_t,
                    u,
                    attention_mask,
                    t,
                    record_hooks=record_hooks,
                    ablate_node_id=ablate_node_id,
                )
                res_t = self.monitor.compute_state_residual(h_next, h_t, attention_mask)
                logits_t = decoder(h_next, attention_mask=attention_mask)
                if prev_logits is not None:
                    output_deltas.append(
                        self.monitor.compute_output_delta(logits_t, prev_logits, attention_mask)
                    )
                lam_raw = self.halting_head(h_next, attention_mask, step_idx=t, t_max=t_max)
                if (t + 1) < t_min:
                    lam_eff = torch.zeros_like(lam_raw)
                else:
                    lam_eff = lam_raw

                residuals.append(res_t)
                all_step_logits.append(logits_t)
                lam_list.append(lam_eff)
                prev_logits = logits_t
                h_t = h_next

            halting_probs = torch.stack(lam_list, dim=-1)  # (B, T_max)
            step_dist = PonderHaltingHead.build_step_distribution(halting_probs)  # (B, T_max)

            step_indices = torch.arange(1, t_max + 1, dtype=step_dist.dtype, device=device)
            expected_steps = (step_dist * step_indices.unsqueeze(0)).sum(dim=-1)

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
            )

        # 3. Dynamic early-exit inference (or CONVERGENCE mode) with active sample slicing.
        active_mask = torch.ones(bsz, dtype=torch.bool, device=device)
        h_active = h_0
        u_active = u
        mask_active = attention_mask
        patience_active = torch.zeros(bsz, dtype=torch.long, device=device)
        prev_logits_active: Tensor | None = None
        rem_active = torch.ones(bsz, dtype=h_0.dtype, device=device)
        cdf_active = torch.zeros(bsz, dtype=h_0.dtype, device=device)

        final_logits: Tensor | None = None
        steps_taken = torch.full((bsz,), t_max, dtype=torch.long, device=device)
        halting_probs_mat = torch.zeros(bsz, t_max, dtype=h_0.dtype, device=device)
        step_dist_mat = torch.zeros(bsz, t_max, dtype=h_0.dtype, device=device)

        residuals = []
        output_deltas = []
        all_step_logits = []

        for t in range(t_max):
            active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                break

            h_next_active = core.step(  # type: ignore[operator]
                h_active,
                u_active,
                mask_active,
                t,
                record_hooks=record_hooks,
                ablate_node_id=ablate_node_id,
            )
            res_active = self.monitor.compute_state_residual(h_next_active, h_active, mask_active)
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

            if (t + 1) >= t_min:
                patience_active = self.monitor.update_patience(
                    patience_active, res_active, d_out_active
                )

            lam_raw = self.halting_head(h_next_active, mask_active, step_idx=t, t_max=t_max)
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
        )
