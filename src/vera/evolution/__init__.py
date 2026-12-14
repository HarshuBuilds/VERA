"""Structural plasticity, contribution tracking, and self-evolution controller for VERA."""

from vera.evolution.controller import (
    ArchitectureScorer,
    EvolutionDecision,
    OptimizerStatePreserver,
    ScoreBreakdown,
    SelfEvolutionController,
)
from vera.evolution.metrics import ContributionTracker, EdgeMetrics, NodeMetrics
from vera.evolution.plasticity import MutationRecord, StructuralPlasticity

__all__ = [
    "ArchitectureScorer",
    "ContributionTracker",
    "EdgeMetrics",
    "EvolutionDecision",
    "MutationRecord",
    "NodeMetrics",
    "OptimizerStatePreserver",
    "ScoreBreakdown",
    "SelfEvolutionController",
    "StructuralPlasticity",
]
