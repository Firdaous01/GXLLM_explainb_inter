"""
Test Data Loading

Unit tests for dataset registry, loader, and text generator.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDatasetRegistry:
    """Test DatasetRegistry class."""
    
    def test_list_datasets(self):
        """Test listing available datasets."""
        from src.data import DatasetRegistry
        
        datasets = DatasetRegistry.list_datasets()
        assert isinstance(datasets, list)
        assert len(datasets) > 0
        assert 'cora' in datasets
    
    def test_get_dataset_info(self):
        """Test getting dataset information."""
        from src.data import DatasetRegistry
        
        info = DatasetRegistry.get_dataset_info('cora')
        assert isinstance(info, dict)
        assert 'num_classes' in info
        assert 'num_features' in info
    
    @pytest.mark.slow
    def test_get_dataset_cora(self):
        """Test loading CORA dataset."""
        from src.data import DatasetRegistry
        
        data = DatasetRegistry.get_dataset('cora')
        assert data is not None
        assert hasattr(data, 'x')
        assert hasattr(data, 'edge_index')
        assert hasattr(data, 'y')


class TestDatasetLoader:
    """Test DatasetLoader class."""
    
    @pytest.mark.slow
    def test_loader_initialization(self):
        """Test DatasetLoader initialization."""
        from src.data import DatasetLoader
        
        loader = DatasetLoader('cora')
        assert loader is not None
        assert loader.num_classes == 7
    
    @pytest.mark.slow
    def test_get_full_data(self):
        """Test getting full graph data."""
        from src.data import DatasetLoader
        
        loader = DatasetLoader('cora')
        data = loader.get_full_data()
        
        assert hasattr(data, 'train_mask')
        assert hasattr(data, 'val_mask')
        assert hasattr(data, 'test_mask')
    
    @pytest.mark.slow
    def test_summary(self):
        """Test loader summary."""
        from src.data import DatasetLoader
        
        loader = DatasetLoader('cora')
        summary = loader.summary()
        
        assert isinstance(summary, dict)
        assert 'dataset' in summary
        assert 'num_nodes' in summary


class TestTextGenerator:
    """Test TextGenerator class."""
    
    @pytest.mark.slow
    def test_from_dataset_loader(self):
        """Test creating TextGenerator from DatasetLoader."""
        from src.data import DatasetLoader, TextGenerator
        
        loader = DatasetLoader('cora')
        text_gen = TextGenerator.from_dataset_loader(loader)
        
        assert text_gen is not None
    
    @pytest.mark.slow
    def test_generate_single(self):
        """Test generating text for single node."""
        from src.data import DatasetLoader, TextGenerator
        
        loader = DatasetLoader('cora')
        text_gen = TextGenerator.from_dataset_loader(loader)
        
        desc = text_gen.generate_single(0)
        assert desc is not None
        assert hasattr(desc, 'text')


# Minimal mock tests that don't require data download
class TestDataModuleMock:
    """Mock tests for data module structure."""
    
    def test_imports(self):
        """Test that all data module imports work."""
        from src.data import DatasetRegistry, DatasetLoader, TextGenerator
        
        assert DatasetRegistry is not None
        assert DatasetLoader is not None
        assert TextGenerator is not None
    
    def test_registry_class_methods(self):
        """Test DatasetRegistry class methods exist."""
        from src.data import DatasetRegistry
        
        assert hasattr(DatasetRegistry, 'list_datasets')
        assert hasattr(DatasetRegistry, 'get_dataset')
        assert hasattr(DatasetRegistry, 'get_dataset_info')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
