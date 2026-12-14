"""Evaluation utilities, structured reports, and benchmark runners for VERA."""

from vera.evaluation.benchmarks import (
    DEFAULT_ABLATIONS,
    DEFAULT_BENCHMARK_MODELS,
    AblationRunner,
    BenchmarkRunner,
    OODLengthSweep,
)
from vera.evaluation.evaluator import EvalReport, Evaluator

__all__ = [
    "AblationRunner",
    "BenchmarkRunner",
    "DEFAULT_ABLATIONS",
    "DEFAULT_BENCHMARK_MODELS",
    "EvalReport",
    "Evaluator",
    "OODLengthSweep",
]
