"""Adaptive recursive computation and halting control for VERA."""

from vera.computation.halting import (
    AdaptiveComputationController,
    AdaptiveOutput,
    ConvergenceMonitor,
    HaltingMode,
    PonderHaltingHead,
    normalize_halting_mode,
)

__all__ = [
    "AdaptiveComputationController",
    "AdaptiveOutput",
    "ConvergenceMonitor",
    "HaltingMode",
    "PonderHaltingHead",
    "normalize_halting_mode",
]
