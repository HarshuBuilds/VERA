"""Training loop, optimization, scheduling, and JSON logging for VERA."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from vera.data.base import TaskSpec, collate_task_batch
from vera.training.checkpoint import load_checkpoint, save_checkpoint
from vera.training.losses import (
    TaskLossAdapter,
    compute_multistep_refinement_loss,
    compute_ponder_task_loss,
)
from vera.utils.config import VERAConfig
from vera.utils.profiling import configure_cpu_threads, count_active_params, get_rss_mb

if TYPE_CHECKING:
    from vera.evaluation.evaluator import EvalReport, Evaluator
    from vera.evolution.controller import SelfEvolutionController
    from vera.evolution.metrics import ContributionTracker
    from vera.training.curriculum import CurriculumScheduler


@dataclass
class TrainConfig:
    """Configuration for the VERA training loop."""

    epochs: int = 20
    lr: float = 2e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    lr_scheduler: str = "cosine"
    eval_interval: int = 1
    num_threads: int = 4
    interop_threads: int = 1
    device: str = "cpu"
    seed: int = 42
    checkpoints_dir: str = "checkpoints"
    experiments_dir: str = "experiments"
    run_name: str | None = None
    save_checkpoints: bool = True
    save_json_logs: bool = True
    measure_eval_latency: bool = False
    ponder_prior_lambda: float = 0.30
    ponder_beta: float = 0.01
    eval_halting_mode: str | None = None
    multistep_supervision: bool = False
    multistep_weight: float = 0.25
    t_min: int = 2

    @classmethod
    def from_vera_config(cls, cfg: VERAConfig, **overrides: Any) -> TrainConfig:
        """Build a TrainConfig from a validated VERAConfig."""
        kwargs: dict[str, Any] = {
            "epochs": int(cfg.training.epochs),
            "lr": float(cfg.training.lr),
            "weight_decay": float(cfg.training.weight_decay),
            "grad_clip_norm": float(cfg.training.grad_clip_norm),
            "lr_scheduler": str(cfg.training.lr_scheduler),
            "eval_interval": int(cfg.training.eval_interval),
            "num_threads": int(cfg.runtime.num_threads),
            "interop_threads": int(cfg.runtime.interop_threads),
            "device": str(cfg.runtime.device),
            "seed": int(cfg.project.seed),
            "checkpoints_dir": str(cfg.paths.checkpoints_dir),
            "experiments_dir": str(cfg.paths.experiments_dir),
            "ponder_prior_lambda": float(cfg.computation.ponder_prior_lambda),
            "ponder_beta": float(cfg.computation.ponder_beta),
            "multistep_supervision": bool(
                getattr(cfg.computation, "multistep_supervision", False)
            ),
            "multistep_weight": float(getattr(cfg.computation, "multistep_weight", 0.25)),
            "t_min": int(getattr(cfg.computation, "t_min", 2)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)


@dataclass
class TrainMetrics:
    """Per-epoch training and validation history plus summary metadata."""

    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    train_metric: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_metric: list[float] = field(default_factory=list)
    val_exact_match: list[float] = field(default_factory=list)
    mean_steps: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    epoch_time_s: list[float] = field(default_factory=list)
    rss_mb: list[float] = field(default_factory=list)
    node_count: list[int] = field(default_factory=list)
    active_params: list[int] = field(default_factory=list)
    evolution_history: list[dict[str, Any]] = field(default_factory=list)
    curriculum_history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    best_val_metric: float = 0.0
    best_checkpoint_path: str | None = None
    last_checkpoint_path: str | None = None
    metrics_json_path: str | None = None
    evolution_log_path: str | None = None
    total_time_s: float = 0.0
    peak_rss_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize training history to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainMetrics:
        """Reconstruct TrainMetrics from a checkpoint dictionary."""
        if not data:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


class Trainer:
    """CPU-first training loop with AdamW, cosine LR, grad clipping, and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        task_spec: TaskSpec,
        config: VERAConfig | TrainConfig | None = None,
        train_config: TrainConfig | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        loss_adapter: TaskLossAdapter | None = None,
        evaluator: Evaluator | None = None,
        evolution_controller: SelfEvolutionController | None = None,
        contribution_tracker: ContributionTracker | None = None,
        curriculum_scheduler: CurriculumScheduler | None = None,
        track_every_n_batches: int = 4,
    ) -> None:
        if isinstance(config, TrainConfig):
            self.vera_config = VERAConfig()
            self.train_config = train_config or config
        elif isinstance(config, VERAConfig):
            self.vera_config = config
            self.train_config = train_config or TrainConfig.from_vera_config(config)
        else:
            self.vera_config = VERAConfig()
            self.train_config = train_config or TrainConfig()

        self.model = model
        self.task_spec = task_spec
        self.device = torch.device(self.train_config.device)
        self.model.to(self.device)

        configure_cpu_threads(
            num_threads=self.train_config.num_threads,
            interop_threads=self.train_config.interop_threads,
        )

        self.loss_adapter = loss_adapter or TaskLossAdapter()
        if evaluator is None:
            from vera.evaluation.evaluator import Evaluator

            evaluator = Evaluator(
                loss_adapter=self.loss_adapter,
                measure_latency=self.train_config.measure_eval_latency,
            )
        self.evaluator = evaluator
        self.evolution_controller = evolution_controller
        self.contribution_tracker = contribution_tracker
        self.curriculum_scheduler = curriculum_scheduler
        self.track_every_n_batches = max(1, int(track_every_n_batches))

        self._custom_optimizer = optimizer is not None
        self._custom_scheduler = scheduler is not None
        self.optimizer = optimizer or AdamW(
            self.model.parameters(),
            lr=self.train_config.lr,
            weight_decay=self.train_config.weight_decay,
        )
        self.scheduler = scheduler if scheduler is not None else self._build_scheduler(
            self.train_config.epochs
        )

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_val_metric = 0.0
        self.metrics = TrainMetrics()
        self.evolution_history: list[dict[str, Any]] = []
        self.curriculum_state: dict[str, Any] | None = None
        self.dataset_manifests: dict[str, Any] | None = None

        run_name = (
            self.train_config.run_name
            or f"{self.task_spec.name}_{self.model.__class__.__name__.lower()}_s{self.train_config.seed}"
        )
        self.run_name = run_name

    def _build_scheduler(self, total_epochs: int) -> Any:
        if str(self.train_config.lr_scheduler).lower() == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, int(total_epochs)),
                eta_min=float(self.train_config.lr) * 0.01,
            )
        return None

    def train_epoch(self, train_loader: DataLoader[Any]) -> dict[str, float]:
        """Run one full training epoch with NaN/Inf guards and gradient clipping."""
        self.model.train()
        total_samples = 0
        loss_sum = 0.0
        metric_sum = 0.0
        steps_sum = 0.0

        has_graph = hasattr(self.model, "graph")
        for batch_idx, batch in enumerate(train_loader):
            batch = batch.to(self.device) if hasattr(batch, "to") else batch
            self.optimizer.zero_grad(set_to_none=True)

            should_track = (
                self.contribution_tracker is not None
                and has_graph
                and (batch_idx % self.track_every_n_batches == 0)
            )
            forward_kwargs: dict[str, Any] = {}
            if should_track:
                forward_kwargs["record_hooks"] = True
            if self.train_config.multistep_supervision and hasattr(
                self.model, "halting_controller"
            ):
                forward_kwargs["decode_all_steps"] = True

            output = (
                self.model(batch, **forward_kwargs)
                if forward_kwargs
                else self.model(batch)
            )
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
            if (
                step_dist is not None
                and all_step_logits is not None
                and len(all_step_logits) > 1
            ):
                loss = compute_ponder_task_loss(
                    self.loss_adapter,
                    output,
                    batch,
                    prior_lambda=float(self.train_config.ponder_prior_lambda),
                    ponder_beta=float(self.train_config.ponder_beta),
                )
            elif (
                self.train_config.multistep_supervision
                and all_step_logits is not None
                and len(all_step_logits) > 1
            ):
                loss = compute_multistep_refinement_loss(
                    self.loss_adapter,
                    output,
                    batch,
                    step_weight=float(self.train_config.multistep_weight),
                    t_min=int(self.train_config.t_min),
                )
            else:
                loss = self.loss_adapter.compute_loss(logits, batch)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss encountered at epoch {self.current_epoch + 1}: {loss.item()}"
                )

            loss.backward()
            if should_track and self.contribution_tracker is not None:
                self.contribution_tracker.step_ema(
                    self.model.graph,  # type: ignore[arg-type]
                    mask=batch.attention_mask,
                    loss_computed=True,
                )
            if self.train_config.grad_clip_norm > 0.0:
                sorted_params = [
                    p
                    for _, p in sorted(self.model.named_parameters(), key=lambda kv: kv[0])
                ]
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    sorted_params, max_norm=float(self.train_config.grad_clip_norm)
                )
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(
                        f"Non-finite gradient norm encountered at epoch {self.current_epoch + 1}: {grad_norm}"
                    )

            self.optimizer.step()

            bs = batch.batch_size
            total_samples += bs
            loss_sum += float(loss.item()) * bs
            steps_tensor = (
                output["steps_taken"]
                if isinstance(output, dict)
                else getattr(output, "steps_taken", None)
            )
            if steps_tensor is not None:
                steps_sum += float(steps_tensor.detach().to(torch.float32).sum().item())
            else:
                steps_sum += float(bs)
            with torch.no_grad():
                batch_metrics = self.loss_adapter.compute_metrics(
                    logits,
                    batch,
                    primary_metric=self.task_spec.primary_metric,
                    secondary_metrics=self.task_spec.secondary_metrics,
                )
                metric_sum += float(batch_metrics["primary"]) * bs

        return {
            "loss": loss_sum / max(1, total_samples),
            "primary_metric": metric_sum / max(1, total_samples),
            "mean_steps": steps_sum / max(1, total_samples),
        }

    def save(self, path: str | Path) -> Path:
        """Save full trainer state to `path`."""
        return save_checkpoint(
            path=path,
            model=self.model,
            config=self.vera_config,
            task_spec=self.task_spec,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=self.current_epoch,
            best_val_loss=self.best_val_loss,
            best_val_metric=self.best_val_metric,
            metrics_history=self.metrics.to_dict(),
            evolution_history=self.evolution_history,
            curriculum_state=self.curriculum_state,
            dataset_manifests=self.dataset_manifests,
        )

    def resume(self, path: str | Path, restore_rng: bool = True) -> dict[str, Any]:
        """Restore model, optimizer, scheduler, RNG, and trainer counters from a checkpoint."""
        loaded = load_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            restore_rng=restore_rng,
            map_location=self.device,
        )
        self.current_epoch = int(loaded["epoch"])
        self.best_val_loss = float(loaded["best_val_loss"])
        self.best_val_metric = float(loaded["best_val_metric"])
        self.evolution_history = list(loaded.get("evolution_history", []))
        self.metrics = TrainMetrics.from_dict(loaded.get("metrics_history", {}))
        self.curriculum_state = loaded.get("curriculum_state")
        self.dataset_manifests = loaded.get("dataset_manifests")
        return loaded

    def _write_metrics_json(self) -> Path | None:
        if not self.train_config.save_json_logs:
            return None
        exp_dir = Path(self.train_config.experiments_dir) / self.run_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        out_path = exp_dir / "metrics.json"
        payload = {
            "run_name": self.run_name,
            "task_spec": self.task_spec.to_dict(),
            "model_type": self.model.__class__.__name__,
            "train_config": asdict(self.train_config),
            "metrics": self.metrics.to_dict(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.metrics.metrics_json_path = str(out_path)
        return out_path

    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any] | None = None,
        epochs: int | None = None,
        resume_from: str | Path | None = None,
        evo_val_loader: DataLoader[Any] | None = None,
        curriculum_scheduler: CurriculumScheduler | None = None,
    ) -> TrainMetrics:
        """Train from `current_epoch + 1` through `target_epochs` and return `TrainMetrics`."""
        if resume_from is not None:
            self.resume(resume_from)

        active_curriculum = (
            curriculum_scheduler
            if curriculum_scheduler is not None
            else self.curriculum_scheduler
        )
        if (
            active_curriculum is not None
            and resume_from is not None
            and self.curriculum_state is not None
        ):
            active_curriculum.load_state_dict(self.curriculum_state)
        elif active_curriculum is not None:
            self.curriculum_state = active_curriculum.state_dict()

        base_batch_size = int(getattr(train_loader, "batch_size", None) or 32)
        base_collate_fn = getattr(train_loader, "collate_fn", None) or collate_task_batch

        target_epochs = int(epochs) if epochs is not None else int(self.train_config.epochs)
        if not self._custom_scheduler and self.current_epoch == 0 and epochs is not None:
            self.scheduler = self._build_scheduler(target_epochs)

        fit_start = time.perf_counter()
        ckpt_dir = Path(self.train_config.checkpoints_dir) / self.run_name

        if self.train_config.save_json_logs:
            exp_dir = Path(self.train_config.experiments_dir) / self.run_name
            evo_log_path: Path | None = exp_dir / "evolution_history.jsonl"
        else:
            evo_log_path = None

        for epoch_idx in range(self.current_epoch + 1, target_epochs + 1):
            epoch_start = time.perf_counter()
            if active_curriculum is not None:
                epoch_train_loader = active_curriculum.build_stage_dataloader(
                    train_loader.dataset,
                    batch_size=base_batch_size,
                    epoch=epoch_idx,
                    collate_fn=base_collate_fn,
                )
            else:
                epoch_train_loader = train_loader

            train_stats = self.train_epoch(epoch_train_loader)
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            if self.scheduler is not None:
                self.scheduler.step()

            val_report: EvalReport | None = None
            if val_loader is not None and (
                epoch_idx % max(1, int(self.train_config.eval_interval)) == 0
                or epoch_idx == target_epochs
            ):
                val_report = self.evaluator.evaluate(
                    model=self.model,
                    dataloader=val_loader,
                    task_spec=self.task_spec,
                    split="val",
                    device=self.device,
                    halting_mode=self.train_config.eval_halting_mode,
                )

            self.current_epoch = epoch_idx
            val_loss = val_report.loss if val_report is not None else train_stats["loss"]
            val_metric = (
                val_report.primary_metric
                if val_report is not None
                else train_stats["primary_metric"]
            )
            val_exact = val_report.exact_match if val_report is not None else 0.0
            mean_steps = (
                val_report.mean_steps
                if val_report is not None
                else train_stats.get("mean_steps", 1.0)
            )

            evo_eval_report: EvalReport | None = None
            active_evo_loader = evo_val_loader if evo_val_loader is not None else val_loader
            if self.evolution_controller is not None and active_evo_loader is not None:
                if evo_val_loader is not None and evo_val_loader is not val_loader:
                    evo_eval_report = self.evaluator.evaluate(
                        model=self.model,
                        dataloader=evo_val_loader,
                        task_spec=self.task_spec,
                        split="evo_val",
                        device=self.device,
                        halting_mode=self.train_config.eval_halting_mode,
                    )
                    evo_trigger_loss = float(evo_eval_report.loss)
                else:
                    evo_trigger_loss = val_loss

                decision = self.evolution_controller.maybe_evolve(
                    epoch=epoch_idx,
                    val_loss=evo_trigger_loss,
                    model=self.model,
                    optimizer=self.optimizer,
                    train_loader=epoch_train_loader,
                    val_loader=active_evo_loader,
                    loss_adapter=self.loss_adapter,
                    tracker=self.contribution_tracker,
                    device=self.device,
                    log_path=evo_log_path,
                )
                if decision is not None:
                    d_dict = decision.to_dict() if hasattr(decision, "to_dict") else dict(decision)
                    self.evolution_history.append(d_dict)
                    self.metrics.evolution_history.append(d_dict)
                    if evo_log_path is not None and evo_log_path.is_file():
                        self.metrics.evolution_log_path = str(evo_log_path)
                    elif getattr(self.evolution_controller, "log_path", None) is not None:
                        ctrl_log = Path(self.evolution_controller.log_path)
                        if ctrl_log.is_file():
                            self.metrics.evolution_log_path = str(ctrl_log)
                    if getattr(decision, "accepted", False) and val_loader is not None:
                        val_report = self.evaluator.evaluate(
                            model=self.model,
                            dataloader=val_loader,
                            task_spec=self.task_spec,
                            split="val",
                            device=self.device,
                            halting_mode=self.train_config.eval_halting_mode,
                        )
                        val_loss = val_report.loss
                        val_metric = val_report.primary_metric
                        val_exact = val_report.exact_match
                        mean_steps = val_report.mean_steps

            if active_curriculum is not None:
                if evo_val_loader is not None and evo_val_loader is not val_loader:
                    if evo_eval_report is None:
                        evo_eval_report = self.evaluator.evaluate(
                            model=self.model,
                            dataloader=evo_val_loader,
                            task_spec=self.task_spec,
                            split="evo_val",
                            device=self.device,
                            halting_mode=self.train_config.eval_halting_mode,
                        )
                    curr_metric = float(evo_eval_report.primary_metric)
                    curr_split_name = str(
                        getattr(getattr(evo_val_loader, "dataset", None), "split", None)
                        or "evo_val"
                    )
                elif val_report is not None:
                    curr_metric = float(val_report.primary_metric)
                    curr_split_name = str(
                        getattr(getattr(val_loader, "dataset", None), "split", None)
                        or "hparam_val"
                    )
                else:
                    curr_metric = float(train_stats["primary_metric"])
                    curr_split_name = "train"
                curr_event = active_curriculum.step(
                    epoch=epoch_idx,
                    dev_metric=curr_metric,
                    split_name=curr_split_name,
                )
                self.metrics.curriculum_history.append(curr_event)
                self.curriculum_state = active_curriculum.state_dict()

            epoch_time = time.perf_counter() - epoch_start
            rss_now = max(get_rss_mb(), val_report.peak_rss_mb if val_report else 0.0)
            graph_obj = getattr(self.model, "graph", None)
            n_nodes = len(graph_obj.nodes) if graph_obj is not None and hasattr(graph_obj, "nodes") else 0
            n_params = count_active_params(self.model)

            self.metrics.epochs.append(epoch_idx)
            self.metrics.train_loss.append(float(train_stats["loss"]))
            self.metrics.train_metric.append(float(train_stats["primary_metric"]))
            self.metrics.val_loss.append(float(val_loss))
            self.metrics.val_metric.append(float(val_metric))
            self.metrics.val_exact_match.append(float(val_exact))
            self.metrics.mean_steps.append(float(mean_steps))
            self.metrics.lr.append(current_lr)
            self.metrics.epoch_time_s.append(float(epoch_time))
            self.metrics.rss_mb.append(float(rss_now))
            self.metrics.node_count.append(int(n_nodes))
            self.metrics.active_params.append(int(n_params))
            self.metrics.peak_rss_mb = max(self.metrics.peak_rss_mb, float(rss_now))

            improved = val_loss < self.best_val_loss
            if improved:
                self.best_val_loss = float(val_loss)
                self.best_val_metric = max(self.best_val_metric, float(val_metric))
                self.metrics.best_epoch = epoch_idx
                self.metrics.best_val_loss = self.best_val_loss
                self.metrics.best_val_metric = float(val_metric)
                if self.train_config.save_checkpoints:
                    best_path = self.save(ckpt_dir / "best.pt")
                    self.metrics.best_checkpoint_path = str(best_path)

            if self.train_config.save_checkpoints:
                last_path = self.save(ckpt_dir / "last.pt")
                self.metrics.last_checkpoint_path = str(last_path)

        self.metrics.total_time_s = float(time.perf_counter() - fit_start)
        if self.train_config.save_checkpoints:
            last_path = self.save(ckpt_dir / "last.pt")
            self.metrics.last_checkpoint_path = str(last_path)
        self._write_metrics_json()
        return self.metrics


__all__ = ["TrainConfig", "TrainMetrics", "Trainer"]
