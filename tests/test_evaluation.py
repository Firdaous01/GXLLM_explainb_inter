"""
Test Evaluation

Unit tests for metrics, statistical tests, and benchmark runner.
"""

import pytest
import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestMetrics:
    """Test standard ML metrics."""
    
    def test_accuracy(self):
        """Test accuracy computation."""
        from src.evaluation import accuracy
        
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 1]  # 5/6 correct
        
        acc = accuracy(y_true, y_pred)
        assert abs(acc - 5/6) < 1e-6
    
    def test_f1_score(self):
        """Test F1 score computation."""
        from src.evaluation import f1_score
        
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 0, 1, 1, 2, 2]
        
        f1 = f1_score(y_true, y_pred, average='macro')
        assert f1 == 1.0
    
    def test_precision(self):
        """Test precision computation."""
        from src.evaluation import precision
        
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 0, 0]
        
        prec = precision(y_true, y_pred, average='macro')
        assert 0 <= prec <= 1
    
    def test_recall(self):
        """Test recall computation."""
        from src.evaluation import recall
        
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 0, 0]
        
        rec = recall(y_true, y_pred, average='macro')
        assert 0 <= rec <= 1
    
    def test_compute_all_metrics(self):
        """Test computing all metrics at once."""
        from src.evaluation import compute_all_metrics
        
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        
        metrics = compute_all_metrics(y_true, y_pred)
        
        assert 'accuracy' in metrics
        assert 'f1_macro' in metrics
        assert 'precision_macro' in metrics
        assert 'recall_macro' in metrics
    
    def test_with_torch_tensors(self):
        """Test metrics with PyTorch tensors."""
        from src.evaluation import accuracy
        
        y_true = torch.tensor([0, 1, 2, 0, 1, 2])
        y_pred = torch.tensor([0, 1, 2, 0, 1, 2])
        
        acc = accuracy(y_true, y_pred)
        assert acc == 1.0


class TestStatisticalTests:
    """Test statistical significance tests."""
    
    def test_paired_t_test(self):
        """Test paired t-test."""
        from src.evaluation import paired_t_test
        
        scores1 = [0.8, 0.82, 0.79, 0.81, 0.83]
        scores2 = [0.75, 0.76, 0.74, 0.77, 0.75]
        
        t_stat, p_value = paired_t_test(scores1, scores2)
        
        assert isinstance(t_stat, float)
        assert 0 <= p_value <= 1
    
    def test_wilcoxon_test(self):
        """Test Wilcoxon signed-rank test."""
        from src.evaluation import wilcoxon_test
        
        scores1 = [0.8, 0.82, 0.79, 0.81, 0.83]
        scores2 = [0.75, 0.76, 0.74, 0.77, 0.75]
        
        stat, p_value = wilcoxon_test(scores1, scores2)
        
        assert 0 <= p_value <= 1
    
    def test_compute_effect_size(self):
        """Test Cohen's d computation."""
        from src.evaluation import compute_effect_size
        
        scores1 = [0.8, 0.82, 0.79, 0.81, 0.83]
        scores2 = [0.75, 0.76, 0.74, 0.77, 0.75]
        
        d = compute_effect_size(scores1, scores2)
        
        assert isinstance(d, float)
    
    def test_interpret_effect_size(self):
        """Test effect size interpretation."""
        from src.evaluation import interpret_effect_size
        
        assert interpret_effect_size(0.1) == "negligible"
        assert interpret_effect_size(0.3) == "small"
        assert interpret_effect_size(0.6) == "medium"
        assert interpret_effect_size(1.0) == "large"
    
    def test_compute_confidence_interval(self):
        """Test confidence interval computation."""
        from src.evaluation import compute_confidence_interval
        
        scores = [0.8, 0.82, 0.79, 0.81, 0.83]
        
        lower, upper = compute_confidence_interval(scores)
        
        assert lower <= np.mean(scores) <= upper
    
    def test_compare_methods(self):
        """Test comprehensive method comparison."""
        from src.evaluation import compare_methods
        
        method_scores = {
            'method_a': [0.8, 0.82, 0.79, 0.81, 0.83],
            'method_b': [0.75, 0.76, 0.74, 0.77, 0.75],
            'method_c': [0.70, 0.72, 0.71, 0.73, 0.72]
        }
        
        results = compare_methods(method_scores)
        
        assert 'summary' in results
        assert 'pairwise' in results
        assert 'rankings' in results


class TestBenchmarkRunner:
    """Test benchmark runner."""
    
    def test_initialization(self):
        """Test BenchmarkRunner initialization."""
        from src.evaluation import BenchmarkRunner
        
        runner = BenchmarkRunner(
            gnn_models=['gcn', 'gat'],
            llm_models=['bert'],
            datasets=['cora'],
            explainers=['random', 'node_only'],
            seeds=[0, 1]
        )
        
        assert runner is not None
        assert len(runner.gnn_models) == 2
    
    def test_get_all_configs(self):
        """Test getting all experiment configurations."""
        from src.evaluation import BenchmarkRunner
        
        runner = BenchmarkRunner(
            gnn_models=['gcn'],
            llm_models=['bert'],
            datasets=['cora'],
            explainers=['random'],
            seeds=[0]
        )
        
        configs = runner.get_all_configs()
        assert len(configs) == 1
        assert configs[0]['gnn_model'] == 'gcn'
    
    def test_add_result(self):
        """Test adding results."""
        from src.evaluation import BenchmarkRunner
        
        runner = BenchmarkRunner(
            gnn_models=['gcn'],
            llm_models=['bert'],
            datasets=['cora'],
            explainers=['random'],
            seeds=[0]
        )
        
        result = {
            'gnn_model': 'gcn',
            'llm_model': 'bert',
            'dataset': 'cora',
            'explainer': 'random',
            'seed': 0,
            'fidelity_positive_mean': 0.8
        }
        
        runner.add_result(result)
        assert len(runner.results) == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
