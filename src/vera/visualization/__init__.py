"""Publication-quality Matplotlib visualizations for VERA."""

from vera.visualization.plots import (
    generate_all_plots,
    plot_architecture_evolution,
    plot_graph_topology,
    plot_halting_distribution,
    plot_ood_generalization,
    plot_pareto_frontier,
    plot_training_curves,
)

__all__ = [
    "generate_all_plots",
    "plot_architecture_evolution",
    "plot_graph_topology",
    "plot_halting_distribution",
    "plot_ood_generalization",
    "plot_pareto_frontier",
    "plot_training_curves",
]
