"""Difficulty-aware CurriculumScheduler with zero-leakage guards and checkpointing."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, Subset

from vera.data.base import collate_task_batch
from vera.data.curriculum import (
    CurriculumStage,
    assert_allowed_curriculum_split,
    build_stage_indices,
    get_curriculum_stages,
)


class CurriculumScheduler:
    """Manage stage progression, anti-forgetting replay, and checkpointable state.

    Strictly forbids access to `final_test`, `ood_test`, and `test` splits in both
    dataloader construction and stage-advancement evaluation.
    """

    def __init__(
        self,
        task_name: str,
        stages: Sequence[CurriculumStage] | None = None,
        replay_ratio: float = 0.20,
        patience_epochs: int = 2,
        min_stage_epochs: int = 1,
        seed: int = 42,
    ) -> None:
        self.task_name = str(task_name)
        resolved_stages = list(stages) if stages is not None else get_curriculum_stages(self.task_name)
        if not resolved_stages:
            raise ValueError("CurriculumScheduler requires at least one CurriculumStage.")
        self.stages: list[CurriculumStage] = resolved_stages

        if not (0.0 <= float(replay_ratio) <= 1.0):
            raise ValueError(f"replay_ratio must be in [0.0, 1.0]; got {replay_ratio}.")
        self.replay_ratio = float(replay_ratio)
        self.patience_epochs = max(1, int(patience_epochs))
        self.min_stage_epochs = max(1, int(min_stage_epochs))
        self.seed = int(seed)

        self.current_stage_idx: int = 0
        self.epochs_in_stage: int = 0
        self.best_stage_metric: float = float("-inf")
        self.no_improve_epochs: int = 0
        self.history: list[dict[str, Any]] = []

    @property
    def current_stage(self) -> CurriculumStage:
        """Return the currently active CurriculumStage."""
        return self.stages[self.current_stage_idx]

    @property
    def is_final_stage(self) -> bool:
        """Return True when the scheduler has reached the final stage."""
        return self.current_stage_idx >= len(self.stages) - 1

    def build_stage_dataloader(
        self,
        train_dataset: Any,
        batch_size: int,
        epoch: int,
        collate_fn: Callable[[Sequence[dict[str, Any]]], Any] = collate_task_batch,
        shuffle: bool = True,
    ) -> DataLoader[Any]:
        """Build a deterministic DataLoader for the active stage with replay mixing."""
        split = getattr(train_dataset, "split", None)
        assert_allowed_curriculum_split(split)

        indices = build_stage_indices(
            task_name=self.task_name,
            dataset=train_dataset,
            current_stage=self.current_stage.stage_idx,
            replay_ratio=self.replay_ratio,
            seed=self.seed + int(epoch),
        )
        subset = Subset(train_dataset, indices)
        generator = torch.Generator()
        generator.manual_seed(self.seed + int(epoch))

        return DataLoader(
            subset,
            batch_size=int(batch_size),
            shuffle=bool(shuffle),
            num_workers=0,
            collate_fn=collate_fn,
            generator=generator,
        )

    def step(
        self,
        epoch: int,
        dev_metric: float,
        split_name: str = "evo_val",
    ) -> dict[str, Any]:
        """Evaluate stage mastery on a dev split and advance stage when criteria hold."""
        assert_allowed_curriculum_split(split_name)

        metric = float(dev_metric)
        self.epochs_in_stage += 1
        stage = self.current_stage

        if metric > self.best_stage_metric:
            self.best_stage_metric = metric
            self.no_improve_epochs = 0
        else:
            self.no_improve_epochs += 1

        advanced = False
        reason = "final_stage" if self.is_final_stage else "hold"

        if not self.is_final_stage:
            if (
                metric >= stage.mastery_threshold
                and self.epochs_in_stage >= self.min_stage_epochs
            ):
                advanced = True
                reason = "mastery"
            elif self.epochs_in_stage >= stage.max_epochs_in_stage:
                advanced = True
                reason = "max_epochs"

        record: dict[str, Any] = {
            "epoch": int(epoch),
            "stage": int(stage.stage_idx),
            "stage_name": str(stage.name),
            "dev_metric": metric,
            "advanced": bool(advanced),
            "reason": reason,
        }
        self.history.append(record)

        if advanced:
            self.current_stage_idx += 1
            self.epochs_in_stage = 0
            self.best_stage_metric = float("-inf")
            self.no_improve_epochs = 0

        return record

    def state_dict(self) -> dict[str, Any]:
        """Serialize scheduler state for checkpoint v2.0 exact resume."""
        return {
            "task_name": self.task_name,
            "stages": [stage.to_dict() for stage in self.stages],
            "replay_ratio": float(self.replay_ratio),
            "patience_epochs": int(self.patience_epochs),
            "min_stage_epochs": int(self.min_stage_epochs),
            "seed": int(self.seed),
            "current_stage_idx": int(self.current_stage_idx),
            "epochs_in_stage": int(self.epochs_in_stage),
            "best_stage_metric": float(self.best_stage_metric),
            "no_improve_epochs": int(self.no_improve_epochs),
            "history": [dict(entry) for entry in self.history],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore exact scheduler state from a serialized dictionary."""
        if "task_name" in state:
            self.task_name = str(state["task_name"])
        if "stages" in state and state["stages"]:
            self.stages = [CurriculumStage.from_dict(s) for s in state["stages"]]
        if "replay_ratio" in state:
            self.replay_ratio = float(state["replay_ratio"])
        if "patience_epochs" in state:
            self.patience_epochs = max(1, int(state["patience_epochs"]))
        if "min_stage_epochs" in state:
            self.min_stage_epochs = max(1, int(state["min_stage_epochs"]))
        if "seed" in state:
            self.seed = int(state["seed"])

        self.current_stage_idx = max(
            0, min(len(self.stages) - 1, int(state.get("current_stage_idx", 0)))
        )
        self.epochs_in_stage = int(state.get("epochs_in_stage", 0))
        self.best_stage_metric = float(state.get("best_stage_metric", float("-inf")))
        self.no_improve_epochs = int(state.get("no_improve_epochs", 0))
        self.history = [dict(entry) for entry in state.get("history", [])]


__all__ = ["CurriculumScheduler"]
