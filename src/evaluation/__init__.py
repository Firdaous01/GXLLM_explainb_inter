"""
Evaluation Module

Provides metrics and benchmarking tools.
"""

from .metrics import (
    accuracy,
    f1_score,
    precision,
    recall,
    confusion_matrix,
    compute_all_metrics
)
from .explainability_metrics import (
    compute_fidelity_positive,
    compute_fidelity_negative,
    compute_sparsity,
    compute_explanation_accuracy,
    evaluate_all_metrics,
    compute_faithfulness_curve
)
from .statistical_tests import (
    paired_t_test,
    wilcoxon_test,
    compute_effect_size,
    interpret_effect_size,
    significance_matrix,
    bonferroni_correction,
    compute_confidence_interval,
    compare_methods
)
from .benchmark_runner import BenchmarkRunner

__all__ = [
    'accuracy',
    'f1_score',
    'precision',
    'recall',
    'confusion_matrix',
    'compute_all_metrics',
    'compute_fidelity_positive',
    'compute_fidelity_negative',
    'compute_sparsity',
    'compute_explanation_accuracy',
    'evaluate_all_metrics',
    'compute_faithfulness_curve',
    'paired_t_test',
    'wilcoxon_test',
    'compute_effect_size',
    'interpret_effect_size',
    'significance_matrix',
    'bonferroni_correction',
    'compute_confidence_interval',
    'compare_methods',
    'BenchmarkRunner'
]
