"""Difficulty-aware curriculum stages, tagging, and anti-forgetting sampling for VERA V2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Any, Mapping, Sequence

import torch

FORBIDDEN_CURRICULUM_SPLITS: frozenset[str] = frozenset({"final_test", "ood_test", "test"})


@dataclass(frozen=True)
class CurriculumStage:
    """Specification for a single curriculum difficulty stage."""

    stage_idx: int
    name: str
    description: str
    mastery_threshold: float
    max_epochs_in_stage: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize stage specification to a JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CurriculumStage:
        """Reconstruct a CurriculumStage from a serialized mapping."""
        return cls(
            stage_idx=int(data["stage_idx"]),
            name=str(data["name"]),
            description=str(data["description"]),
            mastery_threshold=float(data["mastery_threshold"]),
            max_epochs_in_stage=int(data["max_epochs_in_stage"]),
        )


_BENCHMARK_CURRICULUM_STAGES: dict[str, tuple[CurriculumStage, ...]] = {
    "parity_cumulative": (
        CurriculumStage(
            stage_idx=0,
            name="short",
            description="Short binary sequences (L <= 8).",
            mastery_threshold=0.92,
            max_epochs_in_stage=4,
        ),
        CurriculumStage(
            stage_idx=1,
            name="medium",
            description="Medium binary sequences (L <= 12).",
            mastery_threshold=0.90,
            max_epochs_in_stage=5,
        ),
        CurriculumStage(
            stage_idx=2,
            name="full",
            description="Full in-distribution binary sequences (L <= 16).",
            mastery_threshold=0.95,
            max_epochs_in_stage=100,
        ),
    ),
    "balanced_parens": (
        CurriculumStage(
            stage_idx=0,
            name="shallow",
            description="Shallow Dyck-2 strings (d <= 2, L <= 10).",
            mastery_threshold=0.90,
            max_epochs_in_stage=4,
        ),
        CurriculumStage(
            stage_idx=1,
            name="medium",
            description="Medium nesting Dyck-2 strings (d <= 4, L <= 18).",
            mastery_threshold=0.88,
            max_epochs_in_stage=5,
        ),
        CurriculumStage(
            stage_idx=2,
            name="deep",
            description="Deep Dyck-2 strings with hard negatives (L <= 24).",
            mastery_threshold=0.90,
            max_epochs_in_stage=100,
        ),
    ),
    "sorting": (
        CurriculumStage(
            stage_idx=0,
            name="short_unique",
            description="Short unique-element sequences (L <= 8, no duplicates).",
            mastery_threshold=0.88,
            max_epochs_in_stage=4,
        ),
        CurriculumStage(
            stage_idx=1,
            name="medium_repeated",
            description="Longer sequences with optional repeats (L <= 12).",
            mastery_threshold=0.85,
            max_epochs_in_stage=5,
        ),
        CurriculumStage(
            stage_idx=2,
            name="full",
            description="Full sorting sequences including dense duplicates (L <= 16).",
            mastery_threshold=0.90,
            max_epochs_in_stage=100,
        ),
    ),
    "sequence_copy_reverse": (
        CurriculumStage(
            stage_idx=0,
            name="copy_short",
            description="Copy-only short payloads (mode=COPY, L_p <= 8).",
            mastery_threshold=0.92,
            max_epochs_in_stage=4,
        ),
        CurriculumStage(
            stage_idx=1,
            name="copy_reverse_medium",
            description="Copy and reverse payloads (L_p <= 12).",
            mastery_threshold=0.90,
            max_epochs_in_stage=5,
        ),
        CurriculumStage(
            stage_idx=2,
            name="full",
            description="Full variable-length copy and reverse sequences.",
            mastery_threshold=0.95,
            max_epochs_in_stage=100,
        ),
    ),
    "modular_arithmetic": (
        CurriculumStage(
            stage_idx=0,
            name="single_op",
            description="1-op modular expressions (+, -, *).",
            mastery_threshold=0.88,
            max_epochs_in_stage=4,
        ),
        CurriculumStage(
            stage_idx=1,
            name="two_three_op",
            description="2-op and 3-op modular expressions with precedence.",
            mastery_threshold=0.85,
            max_epochs_in_stage=6,
        ),
        CurriculumStage(
            stage_idx=2,
            name="full",
            description="Full 3-op to 5-op modular arithmetic expressions.",
            mastery_threshold=0.90,
            max_epochs_in_stage=100,
        ),
    ),
    "grid_symbolic": (
        CurriculumStage(
            stage_idx=0,
            name="local_position",
            description="Local and position-dependent grid transformation regimes.",
            mastery_threshold=0.88,
            max_epochs_in_stage=4,
        ),
        CurriculumStage(
            stage_idx=1,
            name="global_low_obstacle",
            description="Global-context and low-obstacle combined BFS grids.",
            mastery_threshold=0.85,
            max_epochs_in_stage=5,
        ),
        CurriculumStage(
            stage_idx=2,
            name="full",
            description="Full multi-regime symbolic grid transformations.",
            mastery_threshold=0.90,
            max_epochs_in_stage=100,
        ),
    ),
}


def assert_allowed_curriculum_split(split: str | None) -> None:
    """Enforce zero-leakage guard rejecting test splits inside curriculum logic."""
    if split is not None and str(split) in FORBIDDEN_CURRICULUM_SPLITS:
        raise ValueError(
            f"Zero-leakage guard: curriculum cannot access split {split!r}. "
            f"Forbidden splits: {sorted(FORBIDDEN_CURRICULUM_SPLITS)}."
        )


def get_curriculum_stages(task_name: str) -> list[CurriculumStage]:
    """Return the 3 ordered CurriculumStages for a canonical V2 benchmark task."""
    if task_name not in _BENCHMARK_CURRICULUM_STAGES:
        available = ", ".join(sorted(_BENCHMARK_CURRICULUM_STAGES.keys()))
        raise KeyError(
            f"No curriculum stages defined for task {task_name!r}. "
            f"Available tasks: {available}"
        )
    return list(_BENCHMARK_CURRICULUM_STAGES[task_name])


def _inputs_to_list(inputs: Any) -> list[int]:
    if isinstance(inputs, torch.Tensor):
        return [int(v) for v in inputs.detach().reshape(-1).tolist()]
    return [int(v) for v in inputs]


def _dyck2_input_max_depth(tokens: Sequence[int]) -> int:
    depth = 0
    max_depth = 0
    for tok in tokens:
        if tok in (0, 2):
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif tok in (1, 3):
            depth = max(0, depth - 1)
    return max_depth


def tag_sample_difficulty(task_name: str, sample: Mapping[str, Any]) -> int:
    """Return difficulty stage index (0, 1, or 2) purely from sample inputs and metadata.

    Never reads `sample['targets']` so target labels cannot influence difficulty tagging.
    """
    raw_inputs = sample["inputs"]
    length = int(sample.get("length", len(raw_inputs)))

    if task_name == "parity_cumulative":
        if length <= 8:
            return 0
        if length <= 12:
            return 1
        return 2

    if task_name == "balanced_parens":
        if "max_depth" in sample and sample["max_depth"] is not None:
            max_depth = int(sample["max_depth"])
        else:
            max_depth = _dyck2_input_max_depth(_inputs_to_list(raw_inputs))
        if max_depth <= 2 and length <= 10:
            return 0
        if max_depth <= 4 and length <= 18:
            return 1
        return 2

    if task_name == "sorting":
        if "has_duplicates" in sample and sample["has_duplicates"] is not None:
            has_dup = bool(sample["has_duplicates"])
        else:
            inp_list = _inputs_to_list(raw_inputs)
            has_dup = len(set(inp_list)) < len(inp_list)
        if length <= 8 and not has_dup:
            return 0
        if length <= 12:
            return 1
        return 2

    if task_name == "sequence_copy_reverse":
        inp_list = _inputs_to_list(raw_inputs)
        mode = inp_list[0] if inp_list else 0
        try:
            sep_idx = inp_list.index(10)
            payload_len = max(0, sep_idx - 1)
        except ValueError:
            payload_len = max(0, (length - 2) // 2)
        if mode == 0 and payload_len <= 8:
            return 0
        if payload_len <= 12:
            return 1
        return 2

    if task_name == "modular_arithmetic":
        if "num_ops" in sample and sample["num_ops"] is not None:
            num_ops = int(sample["num_ops"])
        else:
            num_ops = max(0, (length - 1) // 2)
        if num_ops <= 1:
            return 0
        if num_ops <= 3:
            return 1
        return 2

    if task_name == "grid_symbolic":
        regime = str(sample.get("regime", "combined"))
        if regime in {"local", "position"}:
            return 0
        if regime == "global":
            return 1
        inp_list = _inputs_to_list(raw_inputs)
        total_cells = max(1, len(inp_list))
        obstacle_ratio = sum(1 for cell in inp_list if cell == 2) / total_cells
        if obstacle_ratio <= 0.20:
            return 1
        return 2

    available = ", ".join(sorted(_BENCHMARK_CURRICULUM_STAGES.keys()))
    raise KeyError(
        f"No curriculum difficulty tagger defined for task {task_name!r}. "
        f"Available tasks: {available}"
    )


def _sample_cycled(
    pool: Sequence[int],
    count: int,
    rng: random.Random,
) -> list[int]:
    """Deterministically fill `count` items by repeating shuffled passes over `pool`."""
    if count <= 0 or not pool:
        return []
    result: list[int] = []
    while len(result) < count:
        chunk = list(pool)
        rng.shuffle(chunk)
        remaining = count - len(result)
        result.extend(chunk[:remaining])
    return result


def build_stage_indices(
    task_name: str,
    dataset: Any,
    current_stage: int,
    replay_ratio: float = 0.20,
    seed: int = 42,
    match_full_size: bool = True,
    target_size: int | None = None,
) -> list[int]:
    """Select training indices for `current_stage` mixed with anti-forgetting replay.

    When `match_full_size=True` (default) or `target_size` is provided, the active
    stage+replay pool is deterministically oversampled/wrapped via shuffled passes so
    each curriculum epoch matches the target sample budget (default `len(dataset)`).

    Raises `ValueError` if `dataset.split` is in `{'final_test', 'ood_test', 'test'}`.
    Guarantees a non-empty list of indices whenever `len(dataset) > 0` and target > 0.
    """
    split = getattr(dataset, "split", None)
    assert_allowed_curriculum_split(split)

    if not (0.0 <= float(replay_ratio) <= 1.0):
        raise ValueError(f"replay_ratio must be in [0.0, 1.0]; got {replay_ratio}.")

    num_items = len(dataset)
    if num_items == 0:
        return []

    if target_size is not None:
        desired_total: int | None = int(target_size)
        if desired_total < 0:
            raise ValueError(f"target_size must be >= 0; got {target_size}.")
        if desired_total == 0:
            return []
    elif match_full_size:
        desired_total = num_items
    else:
        desired_total = None

    stage_idx = max(0, min(2, int(current_stage)))
    current_indices: list[int] = []
    earlier_indices: list[int] = []

    for idx in range(num_items):
        sample = dataset[idx]
        diff = tag_sample_difficulty(task_name, sample)
        if diff == stage_idx:
            current_indices.append(idx)
        elif diff < stage_idx:
            earlier_indices.append(idx)

    rng = random.Random(int(seed))

    if not current_indices:
        fallback_pool = list(earlier_indices) if earlier_indices else list(range(num_items))
        if desired_total is None:
            rng.shuffle(fallback_pool)
            return fallback_pool
        selected = _sample_cycled(fallback_pool, desired_total, rng)
        rng.shuffle(selected)
        return selected

    has_replay = stage_idx > 0 and float(replay_ratio) > 0.0 and bool(earlier_indices)

    if desired_total is None:
        selected = list(current_indices)
        if has_replay:
            target_replay = max(1, int(round(len(current_indices) * float(replay_ratio))))
            if target_replay <= len(earlier_indices):
                replay_indices = rng.sample(earlier_indices, target_replay)
            else:
                replay_indices = [rng.choice(earlier_indices) for _ in range(target_replay)]
            selected.extend(replay_indices)
        rng.shuffle(selected)
        return selected

    if has_replay and desired_total > 1:
        target_replay = max(1, int(round(desired_total * float(replay_ratio))))
        target_replay = min(target_replay, desired_total - 1)
        target_current = desired_total - target_replay
        selected = _sample_cycled(current_indices, target_current, rng)
        selected.extend(_sample_cycled(earlier_indices, target_replay, rng))
    else:
        selected = _sample_cycled(current_indices, desired_total, rng)

    rng.shuffle(selected)
    return selected


__all__ = [
    "CurriculumStage",
    "FORBIDDEN_CURRICULUM_SPLITS",
    "assert_allowed_curriculum_split",
    "build_stage_indices",
    "get_curriculum_stages",
    "tag_sample_difficulty",
]
