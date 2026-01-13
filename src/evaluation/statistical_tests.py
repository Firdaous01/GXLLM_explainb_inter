"""
Statistical Tests

Statistical significance testing for benchmark comparisons.
"""

from typing import List, Dict, Optional, Tuple, Any
import numpy as np
from scipy import stats


def paired_t_test(
    scores1: List[float],
    scores2: List[float],
    alternative: str = 'two-sided'
) -> Tuple[float, float]:
    """
    Perform paired t-test between two sets of scores.
    
    Args:
        scores1: First set of scores
        scores2: Second set of scores
        alternative: 'two-sided', 'less', or 'greater'
        
    Returns:
        Tuple of (t_statistic, p_value)
    """
    scores1 = np.array(scores1)
    scores2 = np.array(scores2)
    
    if len(scores1) != len(scores2):
        raise ValueError("Score lists must have same length")
    
    if len(scores1) < 2:
        return 0.0, 1.0
    
    result = stats.ttest_rel(scores1, scores2, alternative=alternative)
    return result.statistic, result.pvalue


def wilcoxon_test(
    scores1: List[float],
    scores2: List[float],
    alternative: str = 'two-sided'
) -> Tuple[float, float]:
    """
    Perform Wilcoxon signed-rank test between two sets of scores.
    
    Non-parametric alternative to paired t-test.
    
    Args:
        scores1: First set of scores
        scores2: Second set of scores
        alternative: 'two-sided', 'less', or 'greater'
        
    Returns:
        Tuple of (statistic, p_value)
    """
    scores1 = np.array(scores1)
    scores2 = np.array(scores2)
    
    if len(scores1) != len(scores2):
        raise ValueError("Score lists must have same length")
    
    if len(scores1) < 2:
        return 0.0, 1.0
    
    # Check if differences are non-zero
    diff = scores1 - scores2
    if np.all(diff == 0):
        return 0.0, 1.0
    
    try:
        result = stats.wilcoxon(scores1, scores2, alternative=alternative)
        return result.statistic, result.pvalue
    except ValueError:
        # All differences are zero
        return 0.0, 1.0


def compute_effect_size(
    scores1: List[float],
    scores2: List[float]
) -> float:
    """
    Compute Cohen's d effect size.
    
    Args:
        scores1: First set of scores
        scores2: Second set of scores
        
    Returns:
        Cohen's d value
    """
    scores1 = np.array(scores1)
    scores2 = np.array(scores2)
    
    n1, n2 = len(scores1), len(scores2)
    var1, var2 = np.var(scores1, ddof=1), np.var(scores2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return 0.0
    
    return (np.mean(scores1) - np.mean(scores2)) / pooled_std


def interpret_effect_size(d: float) -> str:
    """
    Interpret Cohen's d effect size.
    
    Args:
        d: Cohen's d value
        
    Returns:
        Interpretation string
    """
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def significance_matrix(
    method_scores: Dict[str, List[float]],
    test: str = 'wilcoxon',
    alpha: float = 0.05
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute pairwise significance matrix between methods.
    
    Args:
        method_scores: Dictionary mapping method names to score lists
        test: Statistical test to use ('ttest' or 'wilcoxon')
        alpha: Significance level
        
    Returns:
        Tuple of (p_value_matrix, method_names)
    """
    methods = list(method_scores.keys())
    n_methods = len(methods)
    
    p_matrix = np.ones((n_methods, n_methods))
    
    test_fn = paired_t_test if test == 'ttest' else wilcoxon_test
    
    for i in range(n_methods):
        for j in range(i + 1, n_methods):
            try:
                _, p_value = test_fn(
                    method_scores[methods[i]],
                    method_scores[methods[j]]
                )
                p_matrix[i, j] = p_value
                p_matrix[j, i] = p_value
            except Exception:
                p_matrix[i, j] = 1.0
                p_matrix[j, i] = 1.0
    
    return p_matrix, methods


def bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05
) -> Tuple[List[float], List[bool]]:
    """
    Apply Bonferroni correction for multiple comparisons.
    
    Args:
        p_values: List of p-values
        alpha: Significance level
        
    Returns:
        Tuple of (adjusted_p_values, significant_flags)
    """
    n = len(p_values)
    adjusted_alpha = alpha / n
    
    adjusted_p = [min(p * n, 1.0) for p in p_values]
    significant = [p < adjusted_alpha for p in p_values]
    
    return adjusted_p, significant


def compute_confidence_interval(
    scores: List[float],
    confidence: float = 0.95
) -> Tuple[float, float]:
    """
    Compute confidence interval for mean.
    
    Args:
        scores: List of scores
        confidence: Confidence level
        
    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    scores = np.array(scores)
    n = len(scores)
    
    if n < 2:
        return scores[0], scores[0] if n == 1 else (0.0, 0.0)
    
    mean = np.mean(scores)
    se = stats.sem(scores)
    
    h = se * stats.t.ppf((1 + confidence) / 2, n - 1)
    
    return mean - h, mean + h


def compare_methods(
    method_scores: Dict[str, List[float]],
    baseline: str = None,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Comprehensive comparison of methods.
    
    Args:
        method_scores: Dictionary of method -> scores
        baseline: Baseline method name (if None, use first)
        alpha: Significance level
        
    Returns:
        Dictionary with comparison results
    """
    methods = list(method_scores.keys())
    
    if baseline is None:
        baseline = methods[0]
    
    results = {
        'summary': {},
        'pairwise': {},
        'rankings': {}
    }
    
    # Summary statistics
    for method, scores in method_scores.items():
        ci_low, ci_high = compute_confidence_interval(scores)
        results['summary'][method] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'ci_lower': ci_low,
            'ci_upper': ci_high
        }
    
    # Pairwise comparisons against baseline
    baseline_scores = method_scores[baseline]
    for method, scores in method_scores.items():
        if method == baseline:
            continue
        
        _, t_pvalue = paired_t_test(scores, baseline_scores)
        _, w_pvalue = wilcoxon_test(scores, baseline_scores)
        effect_d = compute_effect_size(scores, baseline_scores)
        
        results['pairwise'][f"{method}_vs_{baseline}"] = {
            't_test_p': t_pvalue,
            'wilcoxon_p': w_pvalue,
            'cohens_d': effect_d,
            'effect_interpretation': interpret_effect_size(effect_d),
            'significant_t': t_pvalue < alpha,
            'significant_w': w_pvalue < alpha
        }
    
    # Rankings
    means = {m: np.mean(s) for m, s in method_scores.items()}
    ranked = sorted(means.items(), key=lambda x: x[1], reverse=True)
    results['rankings'] = {
        method: rank + 1 for rank, (method, _) in enumerate(ranked)
    }
    
    return results
