"""Core data abstractions, unified batch schema, and collation for VERA."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Literal, Mapping, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset


class TaskMode(str, Enum):
    """Supported prediction and pooling modes across synthetic benchmark tasks."""

    SEQ2SEQ = "seq2seq"
    SEQ_CLS = "seq_cls"
    TABULAR = "tabular"
    GRID2GRID = "grid2grid"


@dataclass(frozen=True)
class TaskSpec:
    """Metadata specification describing a VERA benchmark task."""

    name: str
    task_mode: TaskMode
    input_kind: Literal["tokens", "continuous"]
    vocab_size: int | None
    input_dim: int | None
    output_dim: int
    pad_token_id: int = 0
    pos_mode: Literal["1d", "2d", "none"] = "1d"
    primary_metric: str = "accuracy"
    secondary_metrics: tuple[str, ...] = ()
    grid_shape: tuple[int, int] | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this task specification into a plain JSON/checkpoint-safe dictionary."""
        return {
            "name": self.name,
            "task_mode": self.task_mode.value,
            "input_kind": self.input_kind,
            "vocab_size": self.vocab_size,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "pad_token_id": self.pad_token_id,
            "pos_mode": self.pos_mode,
            "primary_metric": self.primary_metric,
            "secondary_metrics": list(self.secondary_metrics),
            "grid_shape": list(self.grid_shape) if self.grid_shape is not None else None,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        """Reconstruct a TaskSpec from a serialized dictionary."""
        raw_grid = data.get("grid_shape")
        grid_shape = (int(raw_grid[0]), int(raw_grid[1])) if raw_grid is not None else None
        return cls(
            name=str(data["name"]),
            task_mode=TaskMode(data["task_mode"]),
            input_kind=data["input_kind"],
            vocab_size=data.get("vocab_size"),
            input_dim=data.get("input_dim"),
            output_dim=int(data["output_dim"]),
            pad_token_id=int(data.get("pad_token_id", 0)),
            pos_mode=data.get("pos_mode", "1d"),
            primary_metric=str(data.get("primary_metric", "accuracy")),
            secondary_metrics=tuple(data.get("secondary_metrics", ())),
            grid_shape=grid_shape,
            description=str(data.get("description", "")),
        )


@dataclass
class TaskBatch:
    """Unified batch structure emitted by all VERA task dataloaders."""

    inputs: Tensor
    attention_mask: Tensor
    targets: Tensor
    target_mask: Tensor
    lengths: Tensor
    grid_shape: tuple[int, int] | None
    task_name: str
    task_mode: TaskMode

    @property
    def batch_size(self) -> int:
        """Return the number of examples in this batch."""
        return int(self.inputs.shape[0])

    def to(self, device: torch.device | str) -> TaskBatch:
        """Move all tensor fields of the batch to the target device."""
        return TaskBatch(
            inputs=self.inputs.to(device),
            attention_mask=self.attention_mask.to(device),
            targets=self.targets.to(device),
            target_mask=self.target_mask.to(device),
            lengths=self.lengths.to(device),
            grid_shape=self.grid_shape,
            task_name=self.task_name,
            task_mode=self.task_mode,
        )


def _canonicalize_value(val: Any) -> Any:
    """Recursively convert tensors and tuples into JSON-serializable Python primitives."""
    if isinstance(val, Tensor):
        return val.detach().cpu().tolist()
    if isinstance(val, tuple):
        return [_canonicalize_value(v) for v in val]
    if isinstance(val, list):
        return [_canonicalize_value(v) for v in val]
    return val


def compute_dataset_sha256(samples: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA-256 digest over canonical `(inputs, targets, target_mask)` tuples."""
    hasher = hashlib.sha256()
    for sample in samples:
        triple = (
            _canonicalize_value(sample["inputs"]),
            _canonicalize_value(sample["targets"]),
            _canonicalize_value(sample["target_mask"]),
        )
        encoded = json.dumps(triple, separators=(",", ":"), sort_keys=True)
        hasher.update(encoded.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


@dataclass(frozen=True)
class DatasetManifest:
    """Deterministic provenance and integrity manifest for a generated dataset split."""

    task_name: str
    generator_version: str
    seed: int
    split: str
    num_samples: int
    length_or_grid_spec: Any
    dataset_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this manifest into a plain JSON-safe dictionary."""
        return {
            "task_name": self.task_name,
            "generator_version": self.generator_version,
            "seed": int(self.seed),
            "split": self.split,
            "num_samples": int(self.num_samples),
            "length_or_grid_spec": _canonicalize_value(self.length_or_grid_spec),
            "dataset_sha256": self.dataset_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetManifest:
        """Reconstruct a DatasetManifest from a serialized mapping."""
        return cls(
            task_name=str(data["task_name"]),
            generator_version=str(data["generator_version"]),
            seed=int(data["seed"]),
            split=str(data["split"]),
            num_samples=int(data["num_samples"]),
            length_or_grid_spec=data.get("length_or_grid_spec"),
            dataset_sha256=str(data["dataset_sha256"]),
        )


class SyntheticTaskDataset(Dataset[dict[str, Any]]):
    """In-memory deterministic synthetic dataset holding pre-generated task samples."""

    def __init__(
        self,
        spec: TaskSpec,
        samples: Sequence[dict[str, Any]],
        split: str = "train",
        seed: int = 42,
        manifest: DatasetManifest | None = None,
    ) -> None:
        self.spec = spec
        self.samples = list(samples)
        self.split = split
        self.seed = seed
        self.manifest = manifest

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]


def collate_task_batch(samples: Sequence[dict[str, Any]]) -> TaskBatch:
    """Right-pad variable-length samples into a unified TaskBatch."""
    if not samples:
        raise ValueError("Cannot collate an empty batch of samples.")

    first = samples[0]
    task_name = str(first["task_name"])
    task_mode = TaskMode(first["task_mode"])
    grid_shape: tuple[int, int] | None = first.get("grid_shape")
    pad_token_id = int(first.get("pad_token_id", 0))

    batch_size = len(samples)
    lengths_list = [int(s["length"]) for s in samples]
    max_len = max(lengths_list)
    lengths = torch.tensor(lengths_list, dtype=torch.int64)

    first_inp = samples[0]["inputs"]
    if first_inp.ndim == 1:
        inputs = torch.full((batch_size, max_len), pad_token_id, dtype=first_inp.dtype)
    elif first_inp.ndim == 2:
        feat_dim = int(first_inp.shape[1])
        inputs = torch.zeros((batch_size, max_len, feat_dim), dtype=first_inp.dtype)
    else:
        raise ValueError(f"Unsupported sample input ndim={first_inp.ndim}; expected 1 or 2.")

    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)

    first_tgt = samples[0]["targets"]
    is_seq_target = task_mode in (TaskMode.SEQ2SEQ, TaskMode.GRID2GRID)

    if is_seq_target:
        if first_tgt.ndim == 1:
            targets = torch.zeros((batch_size, max_len), dtype=first_tgt.dtype)
        elif first_tgt.ndim == 2:
            out_dim = int(first_tgt.shape[1])
            targets = torch.zeros((batch_size, max_len, out_dim), dtype=first_tgt.dtype)
        else:
            raise ValueError(f"Unsupported sequence target ndim={first_tgt.ndim}.")
        target_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)
    else:
        if first_tgt.ndim == 0:
            targets = torch.zeros((batch_size,), dtype=first_tgt.dtype)
        elif first_tgt.ndim == 1:
            out_dim = int(first_tgt.shape[0])
            targets = torch.zeros((batch_size, out_dim), dtype=first_tgt.dtype)
        else:
            raise ValueError(f"Unsupported pooled target ndim={first_tgt.ndim}.")
        target_mask = torch.zeros((batch_size,), dtype=torch.float32)

    for idx, sample in enumerate(samples):
        if sample.get("grid_shape") != grid_shape:
            raise ValueError(
                f"Inconsistent grid_shape in batch: {sample.get('grid_shape')} vs {grid_shape}"
            )
        seq_len = int(sample["length"])
        inp = sample["inputs"]
        inputs[idx, :seq_len] = inp
        attention_mask[idx, :seq_len] = 1.0

        tgt = sample["targets"]
        tmask = sample["target_mask"]
        if is_seq_target:
            targets[idx, :seq_len] = tgt
            target_mask[idx, :seq_len] = tmask.to(torch.float32)
        else:
            targets[idx] = tgt
            target_mask[idx] = tmask.to(torch.float32)

    return TaskBatch(
        inputs=inputs,
        attention_mask=attention_mask,
        targets=targets,
        target_mask=target_mask,
        lengths=lengths,
        grid_shape=grid_shape,
        task_name=task_name,
        task_mode=task_mode,
    )
