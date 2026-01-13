"""
Visualization Module

Provides plotting and report generation utilities.
"""

from .training_plots import (
    plot_training_curves,
    plot_projector_loss,
    plot_learning_rate
)
from .explanation_viz import (
    visualize_explanation,
    create_explanation_card,
    plot_node_importance
)
from .benchmark_plots import (
    plot_model_comparison_heatmap,
    plot_explainer_comparison_bars,
    plot_fidelity_sparsity_tradeoff,
    plot_dataset_performance_radar,
    generate_latex_tables,
    plot_ablation_results
)
from .report_generator import generate_report

__all__ = [
    'plot_training_curves',
    'plot_projector_loss',
    'plot_learning_rate',
    'visualize_explanation',
    'create_explanation_card',
    'plot_node_importance',
    'plot_model_comparison_heatmap',
    'plot_explainer_comparison_bars',
    'plot_fidelity_sparsity_tradeoff',
    'plot_dataset_performance_radar',
    'generate_latex_tables',
    'plot_ablation_results',
    'generate_report'
]
