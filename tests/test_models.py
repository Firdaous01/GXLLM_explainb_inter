"""
Test Models

Unit tests for GNN, LLM, and projector models.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestGNNFactory:
    """Test GNN factory and models."""
    
    def test_list_models(self):
        """Test listing available GNN models."""
        from src.models.gnn import GNNFactory
        
        models = GNNFactory.list_models()
        assert isinstance(models, list)
        assert 'gcn' in models
        assert 'gat' in models
        assert 'graphsage' in models
    
    def test_create_gcn(self):
        """Test creating GCN model."""
        from src.models.gnn import GNNFactory
        
        model = GNNFactory.create('gcn', in_channels=16, out_channels=7)
        assert model is not None
        assert hasattr(model, 'forward')
    
    def test_create_gat(self):
        """Test creating GAT model."""
        from src.models.gnn import GNNFactory
        
        model = GNNFactory.create('gat', in_channels=16, out_channels=7)
        assert model is not None
        assert hasattr(model, 'get_attention_weights')
    
    def test_create_graphsage(self):
        """Test creating GraphSAGE model."""
        from src.models.gnn import GNNFactory
        
        model = GNNFactory.create('graphsage', in_channels=16, out_channels=7)
        assert model is not None
    
    def test_create_gin(self):
        """Test creating GIN model."""
        from src.models.gnn import GNNFactory
        
        model = GNNFactory.create('gin', in_channels=16, out_channels=7)
        assert model is not None
    
    def test_create_appnp(self):
        """Test creating APPNP model."""
        from src.models.gnn import GNNFactory
        
        model = GNNFactory.create('appnp', in_channels=16, out_channels=7)
        assert model is not None


class TestGNNModels:
    """Test GNN model forward passes."""
    
    @pytest.fixture
    def sample_graph(self):
        """Create sample graph data."""
        num_nodes = 100
        num_features = 16
        num_edges = 500
        
        x = torch.randn(num_nodes, num_features)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        
        return x, edge_index
    
    def test_gcn_forward(self, sample_graph):
        """Test GCN forward pass."""
        from src.models.gnn import GCN
        
        x, edge_index = sample_graph
        model = GCN(in_channels=16, out_channels=7)
        
        out = model(x, edge_index)
        assert out.shape == (100, 7)
    
    def test_gat_forward(self, sample_graph):
        """Test GAT forward pass."""
        from src.models.gnn import GAT
        
        x, edge_index = sample_graph
        model = GAT(in_channels=16, out_channels=7)
        
        out = model(x, edge_index)
        assert out.shape == (100, 7)
    
    def test_get_embeddings(self, sample_graph):
        """Test embedding extraction."""
        from src.models.gnn import GCN
        
        x, edge_index = sample_graph
        model = GCN(in_channels=16, out_channels=7, hidden_channels=64)
        
        embeddings = model.get_embeddings(x, edge_index)
        assert embeddings.shape[0] == 100
        assert embeddings.shape[1] == 64


class TestLLMFactory:
    """Test LLM factory."""
    
    def test_list_models(self):
        """Test listing available LLM models."""
        from src.models.llm import LLMFactory
        
        models = LLMFactory.list_models()
        assert isinstance(models, list)
        assert 'bert-base-uncased' in models
    
    def test_list_core_models(self):
        """Test listing core models."""
        from src.models.llm import LLMFactory
        
        models = LLMFactory.list_core_models()
        assert isinstance(models, list)
        assert len(models) > 0
    
    def test_get_embedding_dim(self):
        """Test getting embedding dimension."""
        from src.models.llm import LLMFactory
        
        dim = LLMFactory.get_embedding_dim('bert-base-uncased')
        assert dim == 768


class TestProjectorFactory:
    """Test projector factory."""
    
    def test_list_projectors(self):
        """Test listing projector types."""
        from src.models.projector import ProjectorFactory
        
        projectors = ProjectorFactory.list_projectors()
        assert 'mlp' in projectors
        assert 'attention' in projectors
    
    def test_create_mlp(self):
        """Test creating MLP projector."""
        from src.models.projector import ProjectorFactory
        
        projector = ProjectorFactory.create('mlp', gnn_dim=64, llm_dim=768)
        assert projector is not None
    
    def test_create_attention(self):
        """Test creating attention projector."""
        from src.models.projector import ProjectorFactory
        
        projector = ProjectorFactory.create('attention', gnn_dim=64, llm_dim=768)
        assert projector is not None


class TestProjectors:
    """Test projector forward passes."""
    
    def test_mlp_forward(self):
        """Test MLP projector forward pass."""
        from src.models.projector import MLPProjector
        
        projector = MLPProjector(gnn_dim=64, llm_dim=768, num_soft_tokens=5)
        x = torch.randn(10, 64)
        
        out = projector(x)
        assert out.shape == (10, 5, 768)
    
    def test_attention_forward(self):
        """Test attention projector forward pass."""
        from src.models.projector import AttentionProjector
        
        projector = AttentionProjector(gnn_dim=64, llm_dim=768, num_soft_tokens=5)
        x = torch.randn(10, 64)
        
        out = projector(x)
        assert out.shape == (10, 5, 768)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
