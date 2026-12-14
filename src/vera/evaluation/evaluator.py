"""Evaluation engine and structured reporting for VERA models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vera.data.base import TaskBatch, TaskMode, TaskSpec
from vera.training.losses import TaskLossAdapter
from vera.utils.profiling import (
    count_active_params,
    count_total_params,
    estimate_step_flops,
    get_rss_mb,
    measure_cpu_latency,
)


@dataclass
class EvalReport:
    """Structured evaluation summary across loss, metrics, compute, and memory."""

    task_name: str
    split: str
    loss: float
    primary_metric_name: str
    primary_metric: float
    exact_match: float
    mean_steps: float
    latency_ms_per_sample: float
    active_params: int
    total_params: int
    est_flops: int
    peak_rss_mb: float
    num_samples: int
    std_steps: float = 0.0
    steps_histogram: dict[int, int] = field(default_factory=dict)
    compute_savings_vs_tmax: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation report to a JSON-safe dictionary."""
        return asdict(self)


def _forward_model(
    model: nn.Module,
    batch: TaskBatch,
    t_max_override: int | None = None,
    halting_mode: Any = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if t_max_override is not None:
        kwargs["t_max_override"] = t_max_override
    if halting_mode is not None:
        kwargs["halting_mode"] = halting_mode
    if kwargs:
        return model(batch, **kwargs)
    return model(batch)


class Evaluator:
    """Evaluates a model on a VERA DataLoader and collects accuracy, compute, and memory metrics."""

    def __init__(
        self,
        loss_adapter: TaskLossAdapter | None = None,
        measure_latency: bool = True,
        latency_runs: int = 3,
    ) -> None:
        self.loss_adapter = loss_adapter or TaskLossAdapter()
        self.measure_latency = measure_latency
        self.latency_runs = latency_runs

    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader[Any],
        task_spec: TaskSpec,
        split: str = "val",
        device: str | torch.device = "cpu",
        t_max_override: int | None = None,
        halting_mode: Any = None,
    ) -> EvalReport:
        """Run evaluation over `dataloader` and return an `EvalReport`."""
        was_training = model.training
        model.eval()

        total_samples = 0
        total_loss_sum = 0.0
        total_valid_input_tokens = 0
        exact_match_sum = 0.0
        correct_tokens = 0.0
        total_valid_targets = 0.0
        peak_rss = get_rss_mb()

        all_steps: list[torch.Tensor] = []
        all_preds: list[torch.Tensor] = []
        all_targets: list[torch.Tensor] = []
        first_batch: TaskBatch | None = None
        num_classes: int | None = None
        is_regression = False

        try:
            with torch.no_grad():
                for batch in dataloader:
                    batch = batch.to(device) if hasattr(batch, "to") else batch
                    if first_batch is None:
                        first_batch = batch

                    output = _forward_model(
                        model,
                        batch,
                        t_max_override=t_max_override,
                        halting_mode=halting_mode,
                    )
                    logits = output["logits"] if isinstance(output, dict) else output.logits
                    steps_taken = (
                        output["steps_taken"]
                        if isinstance(output, dict)
                        else output.steps_taken
                    )

                    loss = self.loss_adapter.compute_loss(logits, batch)
                    bs = batch.batch_size
                    total_samples += bs
                    total_loss_sum += float(loss.item()) * bs
                    all_steps.append(steps_taken.detach().to(torch.float32).cpu().reshape(-1))
                    total_valid_input_tokens += int(batch.attention_mask.sum().item())

                    if batch.targets.is_floating_point():
                        is_regression = True
                    else:
                        squeezed_logits = (
                            logits.squeeze(1)
                            if logits.ndim == 3 and logits.shape[1] == 1 and batch.targets.ndim == 1
                            else logits
                        )
                        num_classes = int(squeezed_logits.shape[-1])
                        preds = squeezed_logits.argmax(dim=-1)
                        mask_bool = batch.target_mask > 0.5

                        if preds.ndim == 2 and batch.targets.ndim == 2:
                            correct_tokens += float(((preds == batch.targets) & mask_bool).sum().item())
                            total_valid_targets += float(mask_bool.sum().item())
                            sample_ok = ((preds == batch.targets) | (~mask_bool)).all(dim=-1) & (
                                mask_bool.sum(dim=-1) > 0
                            )
                            exact_match_sum += float(sample_ok.sum().item())
                        else:
                            correct_tokens += float(((preds == batch.targets) & mask_bool).sum().item())
                            total_valid_targets += float(mask_bool.sum().item())
                            exact_match_sum += float(((preds == batch.targets) & mask_bool).sum().item())

                        all_preds.append(preds[mask_bool].detach().cpu())
                        all_targets.append(batch.targets[mask_bool].detach().cpu())

                    peak_rss = max(peak_rss, get_rss_mb())

            mean_loss = total_loss_sum / max(1, total_samples)
            if all_steps:
                flat_steps = torch.cat(all_steps)
                mean_steps = float(flat_steps.mean().item())
                std_steps = float(flat_steps.std(unbiased=False).item()) if flat_steps.numel() > 1 else 0.0
                uniq, counts = torch.unique(
                    flat_steps.round().to(torch.int64), sorted=True, return_counts=True
                )
                steps_histogram = {int(k): int(v) for k, v in zip(uniq.tolist(), counts.tolist())}
                max_observed = max(1, int(flat_steps.max().item()))
            else:
                mean_steps = 1.0
                std_steps = 0.0
                steps_histogram = {}
                max_observed = 1

            t_max_ref = (
                int(t_max_override)
                if t_max_override is not None
                else int(getattr(model, "t_steps", getattr(model, "num_blocks", max_observed)))
            )
            compute_savings = float(1.0 - (mean_steps / max(1, t_max_ref)))

            metrics: dict[str, float] = {}
            if is_regression:
                exact_match = 0.0
                primary_metric = -mean_loss
                metrics["mse"] = mean_loss
                metrics["primary"] = primary_metric
            else:
                acc = correct_tokens / max(1.0, total_valid_targets)
                exact_match = exact_match_sum / max(1, total_samples)
                metrics = {
                    "accuracy": acc,
                    "token_accuracy": acc,
                    "masked_token_accuracy": acc,
                    "cell_accuracy": acc,
                    "exact_match": exact_match,
                    "exact_grid_match": exact_match,
                }
                if all_preds:
                    flat_preds = torch.cat(all_preds)
                    flat_targets = torch.cat(all_targets)
                    requested = {task_spec.primary_metric, *task_spec.secondary_metrics}
                    if "f1" in requested or (
                        task_spec.name == "balanced_parens" and num_classes == 2
                    ):
                        tp = int(((flat_preds == 1) & (flat_targets == 1)).sum().item())
                        fp = int(((flat_preds == 1) & (flat_targets == 0)).sum().item())
                        fn = int(((flat_preds == 0) & (flat_targets == 1)).sum().item())
                        denom = 2 * tp + fp + fn
                        metrics["f1"] = float(2 * tp / denom) if denom > 0 else 0.0
                    if "macro_f1" in requested and num_classes is not None:
                        f1s: list[float] = []
                        for c_idx in range(num_classes):
                            tp = int(((flat_preds == c_idx) & (flat_targets == c_idx)).sum().item())
                            fp = int(((flat_preds == c_idx) & (flat_targets != c_idx)).sum().item())
                            fn = int(((flat_preds != c_idx) & (flat_targets == c_idx)).sum().item())
                            denom = 2 * tp + fp + fn
                            if denom > 0:
                                f1s.append(2 * tp / denom)
                        metrics["macro_f1"] = float(sum(f1s) / len(f1s)) if f1s else 0.0

                primary_metric = metrics.get(task_spec.primary_metric, acc)
                metrics["primary"] = primary_metric

            latency_ms = 0.0
            if self.measure_latency and first_batch is not None:
                latency_ms = measure_cpu_latency(
                    lambda b: _forward_model(
                        model,
                        b,
                        t_max_override=t_max_override,
                        halting_mode=halting_mode,
                    ),
                    first_batch,
                    warmup=1,
                    runs=max(1, self.latency_runs),
                    batch_size=first_batch.batch_size,
                )

            active_params = count_active_params(model)
            total_params = count_total_params(model)
            avg_tokens = max(1, round(total_valid_input_tokens / max(1, total_samples)))
            est_flops = estimate_step_flops(model, batch_tokens=avg_tokens, steps=mean_steps)
            peak_rss = max(peak_rss, get_rss_mb())
        finally:
            if was_training:
                model.train()

        return EvalReport(
            task_name=task_spec.name,
            split=split,
            loss=float(mean_loss),
            primary_metric_name=task_spec.primary_metric,
            primary_metric=float(primary_metric),
            exact_match=float(exact_match),
            mean_steps=float(mean_steps),
            latency_ms_per_sample=float(latency_ms),
            active_params=int(active_params),
            total_params=int(total_params),
            est_flops=int(est_flops),
            peak_rss_mb=float(peak_rss),
            num_samples=int(total_samples),
            std_steps=float(std_steps),
            steps_histogram=steps_histogram,
            compute_savings_vs_tmax=float(compute_savings),
            metrics=metrics,
        )


__all__ = ["EvalReport", "Evaluator"]
