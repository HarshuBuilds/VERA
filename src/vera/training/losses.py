"""Loss adapters and task evaluation metrics for VERA."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from vera.data.base import TaskBatch, TaskMode


def _normalize_mask(
    mask: Tensor | None,
    reference: Tensor,
) -> Tensor:
    """Broadcast or convert a mask tensor to float32 matching ``reference`` shape."""
    if mask is None:
        return torch.ones_like(reference, dtype=torch.float32)
    m = mask.to(device=reference.device, dtype=torch.float32)
    while m.ndim < reference.ndim:
        m = m.unsqueeze(-1)
    return m


def compute_token_accuracy(
    logits: Tensor,
    targets: Tensor,
    target_mask: Tensor | None = None,
) -> float:
    """Compute masked accuracy for token/grid/classification predictions.

    Supports ``logits`` of shape ``(B, L, C)`` with ``targets`` ``(B, L)``,
    or ``logits`` of shape ``(B, C)`` with ``targets`` ``(B,)``.
    """
    if logits.ndim == 3 and targets.ndim == 2:
        preds = logits.argmax(dim=-1)
        correct = (preds == targets).to(torch.float32)
        mask = _normalize_mask(target_mask, correct)
        denom = mask.sum().item()
        if denom <= 0.0:
            return 0.0
        return float((correct * mask).sum().item() / denom)

    if logits.ndim == 2 and targets.ndim == 1:
        preds = logits.argmax(dim=-1)
        correct = (preds == targets).to(torch.float32)
        mask = _normalize_mask(target_mask, correct)
        denom = mask.sum().item()
        if denom <= 0.0:
            return 0.0
        return float((correct * mask).sum().item() / denom)

    if logits.ndim == 3 and logits.shape[1] == 1 and targets.ndim == 1:
        return compute_token_accuracy(logits.squeeze(1), targets, target_mask)

    raise ValueError(
        f"Unsupported shapes for accuracy: logits={tuple(logits.shape)}, targets={tuple(targets.shape)}"
    )


def compute_exact_match(
    logits: Tensor,
    targets: Tensor,
    target_mask: Tensor | None = None,
) -> float:
    """Compute fraction of batch samples where all masked target positions match exactly."""
    if logits.ndim == 3 and targets.ndim == 2:
        preds = logits.argmax(dim=-1)
        mask = _normalize_mask(target_mask, targets) > 0.5
        valid_counts = mask.sum(dim=-1)
        per_pos_ok = (preds == targets) | (~mask)
        sample_ok = per_pos_ok.all(dim=-1) & (valid_counts > 0)
        if valid_counts.numel() == 0:
            return 0.0
        return float(sample_ok.to(torch.float32).mean().item())

    if logits.ndim == 2 and targets.ndim == 1:
        return compute_token_accuracy(logits, targets, target_mask)

    if logits.ndim == 3 and logits.shape[1] == 1 and targets.ndim == 1:
        return compute_token_accuracy(logits.squeeze(1), targets, target_mask)

    raise ValueError(
        f"Unsupported shapes for exact_match: logits={tuple(logits.shape)}, targets={tuple(targets.shape)}"
    )


def compute_binary_f1(
    logits: Tensor,
    targets: Tensor,
    target_mask: Tensor | None = None,
) -> float:
    """Compute binary F1 score (class 1 positive), e.g. for ``balanced_parens``."""
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits.squeeze(1)

    if logits.ndim == 2 and logits.shape[-1] >= 2:
        preds = logits.argmax(dim=-1).reshape(-1)
    elif logits.ndim == 2 and logits.shape[-1] == 1:
        preds = (logits.squeeze(-1) > 0.0).to(torch.long).reshape(-1)
    elif logits.ndim == 1:
        preds = (logits > 0.0).to(torch.long).reshape(-1)
    else:
        preds = logits.argmax(dim=-1).reshape(-1)

    t_flat = targets.reshape(-1).to(torch.long)
    if target_mask is not None:
        m_flat = target_mask.reshape(-1) > 0.5
        preds = preds[m_flat]
        t_flat = t_flat[m_flat]

    if t_flat.numel() == 0:
        return 0.0

    tp = int(((preds == 1) & (t_flat == 1)).sum().item())
    fp = int(((preds == 1) & (t_flat == 0)).sum().item())
    fn = int(((preds == 0) & (t_flat == 1)).sum().item())
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return float(2 * tp / denom)


def compute_macro_f1(
    logits: Tensor,
    targets: Tensor,
    num_classes: int | None = None,
    target_mask: Tensor | None = None,
) -> float:
    """Compute unweighted macro-F1 across classes present or up to ``num_classes``."""
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits.squeeze(1)

    c = num_classes if num_classes is not None else logits.shape[-1]
    preds = logits.argmax(dim=-1).reshape(-1)
    t_flat = targets.reshape(-1).to(torch.long)
    if target_mask is not None:
        m_flat = target_mask.reshape(-1) > 0.5
        preds = preds[m_flat]
        t_flat = t_flat[m_flat]

    if t_flat.numel() == 0:
        return 0.0

    f1_scores: list[float] = []
    for cls_idx in range(c):
        tp = int(((preds == cls_idx) & (t_flat == cls_idx)).sum().item())
        fp = int(((preds == cls_idx) & (t_flat != cls_idx)).sum().item())
        fn = int(((preds != cls_idx) & (t_flat == cls_idx)).sum().item())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_scores.append(2 * tp / denom)
    if not f1_scores:
        return 0.0
    return float(sum(f1_scores) / len(f1_scores))


class TaskLossAdapter:
    """Computes masked task loss and metrics across all VERA ``TaskMode`` variants."""

    def compute_loss(
        self,
        logits: Tensor,
        batch: TaskBatch,
    ) -> Tensor:
        """Compute scalar loss for ``batch`` according to ``batch.task_mode``."""
        return self.compute_loss_from_tensors(
            logits=logits,
            targets=batch.targets,
            task_mode=batch.task_mode,
            target_mask=batch.target_mask,
        )

    def compute_loss_from_tensors(
        self,
        logits: Tensor,
        targets: Tensor,
        task_mode: TaskMode,
        target_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute scalar masked loss from raw tensors and ``TaskMode``."""
        if task_mode in (TaskMode.SEQ2SEQ, TaskMode.GRID2GRID):
            return self._sequence_loss(logits, targets, target_mask)
        if task_mode in (TaskMode.SEQ_CLS, TaskMode.TABULAR):
            return self._pooled_loss(logits, targets, target_mask)
        raise ValueError(f"Unsupported task_mode: {task_mode}")

    @staticmethod
    def _sequence_loss(
        logits: Tensor,
        targets: Tensor,
        target_mask: Tensor | None,
    ) -> Tensor:
        if logits.ndim != 3:
            raise ValueError(
                f"Expected 3D logits (B, L, C) for sequence/grid task, got {tuple(logits.shape)}"
            )
        b, l, c = logits.shape
        if targets.is_floating_point():
            target_t = targets
            if target_t.ndim == 2 and c == 1:
                target_t = target_t.unsqueeze(-1)
            per_pos = F.mse_loss(logits, target_t, reduction="none").mean(dim=-1)
            mask = _normalize_mask(target_mask, per_pos)
            return (per_pos * mask).sum() / mask.sum().clamp(min=1.0)

        mask = _normalize_mask(target_mask, targets)
        # Guard against out-of-range pad target IDs on masked-out positions.
        safe_targets = torch.where(
            mask > 0.5,
            targets.to(torch.long),
            torch.zeros_like(targets, dtype=torch.long),
        )
        per_pos = F.cross_entropy(
            logits.reshape(b * l, c),
            safe_targets.reshape(b * l),
            reduction="none",
        )
        mask_flat = mask.reshape(b * l)
        return (per_pos * mask_flat).sum() / mask_flat.sum().clamp(min=1.0)

    @staticmethod
    def _pooled_loss(
        logits: Tensor,
        targets: Tensor,
        target_mask: Tensor | None,
    ) -> Tensor:
        if logits.ndim == 3 and logits.shape[1] == 1:
            logits = logits.squeeze(1)
        if logits.ndim != 2:
            raise ValueError(
                f"Expected 2D logits (B, C) for seq_cls/tabular task, got {tuple(logits.shape)}"
            )
        if targets.is_floating_point():
            target_t = targets
            if target_t.ndim == 1 and logits.shape[-1] == 1:
                target_t = target_t.unsqueeze(-1)
            per_sample = F.mse_loss(logits, target_t, reduction="none")
            if per_sample.ndim > 1:
                per_sample = per_sample.mean(dim=-1)
            mask = _normalize_mask(target_mask, per_sample)
            return (per_sample * mask).sum() / mask.sum().clamp(min=1.0)

        mask = _normalize_mask(target_mask, targets)
        safe_targets = torch.where(
            mask > 0.5,
            targets.to(torch.long),
            torch.zeros_like(targets, dtype=torch.long),
        )
        per_sample = F.cross_entropy(logits, safe_targets, reduction="none")
        return (per_sample * mask).sum() / mask.sum().clamp(min=1.0)

    def compute_per_sample_loss(
        self,
        logits: Tensor,
        batch: TaskBatch,
    ) -> Tensor:
        """Compute per-sample loss tensor of shape `(B,)` respecting `batch.task_mode` and masks."""
        targets = batch.targets
        target_mask = batch.target_mask
        if batch.task_mode in (TaskMode.SEQ2SEQ, TaskMode.GRID2GRID):
            if logits.ndim != 3:
                raise ValueError(
                    f"Expected 3D logits (B, L, C) for sequence/grid task, got {tuple(logits.shape)}"
                )
            b, l, c = logits.shape
            if targets.is_floating_point():
                target_t = targets.unsqueeze(-1) if (targets.ndim == 2 and c == 1) else targets
                per_pos = F.mse_loss(logits, target_t, reduction="none").mean(dim=-1)
                mask = _normalize_mask(target_mask, per_pos)
                return (per_pos * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
            mask = _normalize_mask(target_mask, targets)
            safe_targets = torch.where(
                mask > 0.5,
                targets.to(torch.long),
                torch.zeros_like(targets, dtype=torch.long),
            )
            per_pos = F.cross_entropy(
                logits.reshape(b * l, c),
                safe_targets.reshape(b * l),
                reduction="none",
            ).reshape(b, l)
            return (per_pos * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

        if batch.task_mode in (TaskMode.SEQ_CLS, TaskMode.TABULAR):
            if logits.ndim == 3 and logits.shape[1] == 1:
                logits = logits.squeeze(1)
            if logits.ndim != 2:
                raise ValueError(
                    f"Expected 2D logits (B, C) for seq_cls/tabular task, got {tuple(logits.shape)}"
                )
            if targets.is_floating_point():
                target_t = (
                    targets.unsqueeze(-1) if (targets.ndim == 1 and logits.shape[-1] == 1) else targets
                )
                per_sample = F.mse_loss(logits, target_t, reduction="none")
                if per_sample.ndim > 1:
                    per_sample = per_sample.mean(dim=-1)
                mask = _normalize_mask(target_mask, per_sample)
                return per_sample * mask
            mask = _normalize_mask(target_mask, targets)
            safe_targets = torch.where(
                mask > 0.5,
                targets.to(torch.long),
                torch.zeros_like(targets, dtype=torch.long),
            )
            per_sample = F.cross_entropy(logits, safe_targets, reduction="none")
            return per_sample * mask

        raise ValueError(f"Unsupported task_mode: {batch.task_mode}")

    def compute_metrics(
        self,
        logits: Tensor,
        batch: TaskBatch,
        primary_metric: str = "accuracy",
        secondary_metrics: Sequence[str] = (),
    ) -> dict[str, float]:
        """Compute accuracy, exact match, and task-specific metrics for a batch."""
        targets = batch.targets
        mask = batch.target_mask
        if targets.is_floating_point():
            mse = float(
                self.compute_loss_from_tensors(
                    logits, targets, batch.task_mode, mask
                ).item()
            )
            return {"mse": mse, "primary": -mse}

        acc = compute_token_accuracy(logits, targets, mask)
        exact = compute_exact_match(logits, targets, mask)
        metrics: dict[str, float] = {
            "accuracy": acc,
            "token_accuracy": acc,
            "masked_token_accuracy": acc,
            "cell_accuracy": acc,
            "exact_match": exact,
            "exact_grid_match": exact,
        }

        requested = {primary_metric, *secondary_metrics}
        if "f1" in requested or (
            batch.task_name == "balanced_parens" and logits.shape[-1] == 2
        ):
            metrics["f1"] = compute_binary_f1(logits, targets, mask)
        if "macro_f1" in requested:
            metrics["macro_f1"] = compute_macro_f1(
                logits, targets, num_classes=logits.shape[-1], target_mask=mask
            )

        if primary_metric in metrics:
            metrics["primary"] = metrics[primary_metric]
        else:
            metrics["primary"] = acc
        return metrics


def ponder_kl_loss(
    step_distribution: Tensor,
    prior_lambda: float = 0.30,
    eps: float = 1e-8,
) -> Tensor:
    """Compute batch-mean KL(p || p_G(prior_lambda)) over truncated geometric prior."""
    if not (0.0 < prior_lambda < 1.0):
        raise ValueError(f"prior_lambda must be in (0, 1), got {prior_lambda}")
    t_steps = int(step_distribution.shape[-1])
    if t_steps <= 1:
        return step_distribution.sum() * 0.0

    steps = torch.arange(
        t_steps, device=step_distribution.device, dtype=step_distribution.dtype
    )
    raw_prior = float(prior_lambda) * ((1.0 - float(prior_lambda)) ** steps)
    prior = raw_prior / raw_prior.sum().clamp(min=eps)

    p_safe = step_distribution.clamp(min=0.0)
    kl = (
        p_safe * (torch.log(p_safe + eps) - torch.log(prior.unsqueeze(0) + eps))
    ).sum(dim=-1)
    return kl.mean().clamp(min=0.0)


def compute_ponder_task_loss(
    loss_adapter: TaskLossAdapter,
    output: Any,
    batch: TaskBatch,
    prior_lambda: float = 0.30,
    ponder_beta: float = 0.01,
) -> Tensor:
    """Compute PonderNet objective: E_{t~p}[L_task(y_t, y)] + beta * KL(p || p_G)."""
    logits = output["logits"] if isinstance(output, dict) else output.logits
    all_step_logits = (
        output["all_step_logits"]
        if isinstance(output, dict)
        else getattr(output, "all_step_logits", None)
    )
    step_dist = (
        output["step_distribution"]
        if isinstance(output, dict)
        else getattr(output, "step_distribution", None)
    )
    if step_dist is None or not all_step_logits or len(all_step_logits) <= 1:
        return loss_adapter.compute_loss(logits, batch)

    step_losses = torch.stack(
        [loss_adapter.compute_per_sample_loss(lg, batch) for lg in all_step_logits],
        dim=-1,
    )
    expected_task_loss = (step_dist * step_losses).sum(dim=-1).mean()
    kl = ponder_kl_loss(step_dist, prior_lambda=prior_lambda)
    return expected_task_loss + float(ponder_beta) * kl


def compute_multistep_refinement_loss(
    loss_adapter: TaskLossAdapter,
    output: Any,
    batch: TaskBatch,
    step_weight: float = 0.3,
    t_min: int = 2,
) -> Tensor:
    """Combine final-step task loss with progressively weighted intermediate-step losses."""
    logits = output["logits"] if isinstance(output, dict) else output.logits
    all_step_logits = (
        output["all_step_logits"]
        if isinstance(output, dict)
        else getattr(output, "all_step_logits", None)
    )
    final_loss = loss_adapter.compute_loss(logits, batch)
    if not all_step_logits or len(all_step_logits) <= 1 or float(step_weight) <= 0.0:
        return final_loss

    num_steps = len(all_step_logits)
    start_idx = max(0, min(num_steps - 1, int(t_min) - 1))
    indices = list(range(start_idx, num_steps - 1))
    if not indices:
        indices = list(range(0, num_steps - 1))

    raw_weights = [float(idx + 1) for idx in indices]
    weight_sum = sum(raw_weights)
    aux_loss = final_loss.new_zeros(())
    for w, idx in zip(raw_weights, indices):
        step_loss = loss_adapter.compute_loss(all_step_logits[idx], batch)
        aux_loss = aux_loss + (w / weight_sum) * step_loss

    return final_loss + float(step_weight) * aux_loss


__all__ = [
    "TaskLossAdapter",
    "compute_binary_f1",
    "compute_exact_match",
    "compute_macro_f1",
    "compute_multistep_refinement_loss",
    "compute_ponder_task_loss",
    "compute_token_accuracy",
    "ponder_kl_loss",
]
