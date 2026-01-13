"""
Test Explainers

Unit tests for explainer implementations.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestExplainerFactory:
    """Test explainer factory."""
    
    def test_list_explainers(self):
        """Test listing available explainers."""
        from src.models.explainers import ExplainerFactory
        
        explainers = ExplainerFactory.list_explainers()
        assert isinstance(explainers, list)
        assert 'gxllm' in explainers
        assert 'gnnexplainer' in explainers
        assert 'pgexplainer' in explainers
        assert 'random' in explainers
    
    def test_list_baselines(self):
        """Test listing baseline explainers."""
        from src.models.explainers import ExplainerFactory
        
        baselines = ExplainerFactory.list_baselines()
        assert 'gxllm' not in baselines
        assert 'gnnexplainer' in baselines


class TestExplanationDataclass:
    """Test Explanation dataclass."""
    
    def test_create_explanation(self):
        """Test creating Explanation object."""
        from src.models.explainers import Explanation
        
        expl = Explanation(
            target_node=0,
            explanation_nodes=[0, 1, 2],
            explanation_edges=[(0, 1), (1, 2)]
        )
        
        assert expl.target_node == 0
        assert len(expl.explanation_nodes) == 3
        assert expl.num_explanation_edges == 2
    
    def test_to_dict(self):
        """Test converting Explanation to dict."""
        from src.models.explainers import Explanation
        
        expl = Explanation(
            target_node=0,
            explanation_nodes=[0, 1, 2],
            explanation_edges=[(0, 1)],
            prediction=3,
            prediction_confidence=0.9
        )
        
        d = expl.to_dict()
        assert d['target_node'] == 0
        assert d['prediction'] == 3
        assert d['prediction_confidence'] == 0.9
    
    def test_from_dict(self):
        """Test creating Explanation from dict."""
        from src.models.explainers import Explanation
        
        d = {
            'target_node': 5,
            'explanation_nodes': [5, 6, 7],
            'explanation_edges': [(5, 6)],
            'prediction': 2
        }
        
        expl = Explanation.from_dict(d)
        assert expl.target_node == 5
        assert expl.prediction == 2
    
    def test_get_top_k_nodes(self):
        """Test getting top-k important nodes."""
        from src.models.explainers import Explanation
        
        expl = Explanation(
            target_node=0,
            explanation_nodes=[0, 1, 2, 3],
            explanation_edges=[],
            node_importance={0: 1.0, 1: 0.8, 2: 0.5, 3: 0.3}
        )
        
        top_k = expl.get_top_k_nodes(k=2)
        assert len(top_k) == 2
        assert 0 in top_k
        assert 1 in top_k


class TestBaseExplainer:
    """Test base explainer functionality."""
    
    @pytest.fixture
    def sample_model_and_data(self):
        """Create sample model and data."""
        from src.models.gnn import GCN
        from torch_geometric.data import Data
        
        # Create model
        model = GCN(in_channels=16, out_channels=7)
        
        # Create data
        num_nodes = 100
        x = torch.randn(num_nodes, 16)
        edge_index = torch.randint(0, num_nodes, (2, 500))
        y = torch.randint(0, 7, (num_nodes,))
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[:60] = True
        test_mask = ~train_mask
        
        data = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            train_mask=train_mask,
            test_mask=test_mask
        )
        
        return model, data
    
    def test_random_explainer(self, sample_model_and_data):
        """Test random explainer."""
        from src.models.explainers import RandomExplainer
        
        model, data = sample_model_and_data
        explainer = RandomExplainer(model, data, num_hops=2, top_k_nodes=5)
        
        expl = explainer.explain_node(0)
        
        assert expl.target_node == 0
        assert 0 in expl.explanation_nodes
        assert len(expl.explanation_nodes) <= 10  # top_k + some
    
    def test_node_only_explainer(self, sample_model_and_data):
        """Test node-only explainer."""
        from src.models.explainers import NodeOnlyExplainer
        
        model, data = sample_model_and_data
        explainer = NodeOnlyExplainer(model, data)
        
        expl = explainer.explain_node(5)
        
        assert expl.target_node == 5
        assert expl.explanation_nodes == [5]
        assert len(expl.explanation_edges) == 0
    
    def test_attention_explainer(self, sample_model_and_data):
        """Test attention explainer."""
        from src.models.explainers import AttentionExplainer
        
        model, data = sample_model_and_data
        explainer = AttentionExplainer(model, data)
        
        expl = explainer.explain_node(10)
        
        assert expl.target_node == 10
        assert len(expl.explanation_nodes) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
