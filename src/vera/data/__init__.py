"""Data module exports for VERA synthetic benchmarks."""

from vera.data.base import (
    DatasetManifest,
    SyntheticTaskDataset,
    TaskBatch,
    TaskMode,
    TaskSpec,
    collate_task_batch,
    compute_dataset_sha256,
)
from vera.data.tasks import (
    DIAGNOSTIC_TASK_REGISTRY,
    GRID_REGIMES,
    TASK_REGISTRY,
    build_modular_arithmetic_tabular_dataset,
    build_task_dataloaders,
    build_task_dataset,
    get_task_spec,
    is_valid_dyck2,
)
from vera.data.verifiers import (
    simulate_grid_transform,
    verify_copy_reverse,
    verify_cumulative_parity,
    verify_dataset,
    verify_dyck2,
    verify_grid_transform,
    verify_modular_expr,
    verify_sample,
    verify_sorting,
)

__all__ = [
    "DIAGNOSTIC_TASK_REGISTRY",
    "DatasetManifest",
    "GRID_REGIMES",
    "TASK_REGISTRY",
    "SyntheticTaskDataset",
    "TaskBatch",
    "TaskMode",
    "TaskSpec",
    "build_modular_arithmetic_tabular_dataset",
    "build_task_dataloaders",
    "build_task_dataset",
    "collate_task_batch",
    "compute_dataset_sha256",
    "get_task_spec",
    "is_valid_dyck2",
    "simulate_grid_transform",
    "verify_copy_reverse",
    "verify_cumulative_parity",
    "verify_dataset",
    "verify_dyck2",
    "verify_grid_transform",
    "verify_modular_expr",
    "verify_sample",
    "verify_sorting",
]
