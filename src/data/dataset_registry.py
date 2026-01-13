"""
Dataset Registry for GXLLM Benchmark

Provides a unified interface to load graph datasets from PyTorch Geometric.
Supports: CORA, CiteSeer, PubMed, WikiCS, Amazon-Photo, Coauthor-CS
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import yaml
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, WikiCS, Amazon, Coauthor
from torch_geometric.transforms import NormalizeFeatures


@dataclass
class DatasetInfo:
    """Information about a dataset."""
    name: str
    full_name: str
    dataset_type: str
    num_classes: int
    num_features: int
    num_nodes: int
    num_edges: int
    class_names: List[str]
    task: str


class DatasetRegistry:
    """
    Central registry for loading graph datasets.
    
    Provides a unified interface to load various graph datasets from
    PyTorch Geometric with consistent preprocessing and splitting.
    """
    
    # Mapping of dataset names to PyG classes and loading functions
    _DATASET_LOADERS = {
        'cora': ('Planetoid', {'name': 'Cora'}),
        'citeseer': ('Planetoid', {'name': 'CiteSeer'}),
        'pubmed': ('Planetoid', {'name': 'PubMed'}),
        'wikics': ('WikiCS', {}),
        'amazon-photo': ('Amazon', {'name': 'Photo'}),
        'coauthor-cs': ('Coauthor', {'name': 'CS'}),
    }
    
    def __init__(
        self, 
        data_dir: str = "./data",
        config_path: Optional[str] = None
    ):
        """
        Initialize the dataset registry.
        
        Args:
            data_dir: Directory to store/load datasets
            config_path: Path to dataset configuration YAML file
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Load config if provided
        self.config = {}
        if config_path:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        
        self._cached_datasets: Dict[str, Data] = {}
    
    def list_datasets(self) -> List[str]:
        """
        List all available dataset names.
        
        Returns:
            List of dataset names that can be loaded
        """
        return list(self._DATASET_LOADERS.keys())
    
    def get_dataset(
        self, 
        name: str, 
        normalize_features: bool = True,
        use_cache: bool = True
    ) -> Data:
        """
        Load a dataset by name.
        
        Args:
            name: Dataset name (e.g., 'cora', 'citeseer')
            normalize_features: Whether to normalize node features
            use_cache: Whether to use cached dataset if available
            
        Returns:
            PyG Data object containing the graph
            
        Raises:
            ValueError: If dataset name is not recognized
        """
        name = name.lower()
        
        if name not in self._DATASET_LOADERS:
            raise ValueError(
                f"Unknown dataset: {name}. "
                f"Available: {self.list_datasets()}"
            )
        
        # Check cache
        cache_key = f"{name}_norm{normalize_features}"
        if use_cache and cache_key in self._cached_datasets:
            return self._cached_datasets[cache_key]
        
        # Load dataset
        dataset = self._load_dataset(name, normalize_features)
        
        if use_cache:
            self._cached_datasets[cache_key] = dataset
        
        return dataset
    
    def _load_dataset(
        self, 
        name: str, 
        normalize_features: bool
    ) -> Data:
        """
        Internal method to load a dataset.
        
        Args:
            name: Dataset name
            normalize_features: Whether to normalize features
            
        Returns:
            PyG Data object
        """
        loader_name, kwargs = self._DATASET_LOADERS[name]
        transform = NormalizeFeatures() if normalize_features else None
        
        if loader_name == 'Planetoid':
            dataset = Planetoid(
                root=str(self.data_dir / 'Planetoid'),
                transform=transform,
                **kwargs
            )
            data = dataset[0]
            
        elif loader_name == 'WikiCS':
            dataset = WikiCS(
                root=str(self.data_dir / 'WikiCS'),
                transform=transform
            )
            data = dataset[0]
            # WikiCS has multiple splits, use the first one
            if hasattr(data, 'train_mask') and data.train_mask.dim() > 1:
                data.train_mask = data.train_mask[:, 0]
                data.val_mask = data.val_mask[:, 0]
                # WikiCS doesn't have test_mask in the same format
                if hasattr(data, 'stopping_mask'):
                    data.test_mask = data.stopping_mask[:, 0]
                else:
                    # Create test mask from remaining nodes
                    data.test_mask = ~(data.train_mask | data.val_mask)
                    
        elif loader_name == 'Amazon':
            dataset = Amazon(
                root=str(self.data_dir / 'Amazon'),
                transform=transform,
                **kwargs
            )
            data = dataset[0]
            # Amazon doesn't have predefined splits, create random splits
            data = self._create_random_splits(data, train_ratio=0.1, val_ratio=0.1)
            
        elif loader_name == 'Coauthor':
            dataset = Coauthor(
                root=str(self.data_dir / 'Coauthor'),
                transform=transform,
                **kwargs
            )
            data = dataset[0]
            # Coauthor doesn't have predefined splits, create random splits
            data = self._create_random_splits(data, train_ratio=0.1, val_ratio=0.1)
        
        else:
            raise ValueError(f"Unknown loader: {loader_name}")
        
        # Store dataset name for reference
        data.dataset_name = name
        
        return data
    
    def _create_random_splits(
        self, 
        data: Data, 
        train_ratio: float = 0.1,
        val_ratio: float = 0.1,
        seed: int = 42
    ) -> Data:
        """
        Create random train/val/test splits for a dataset.
        
        Args:
            data: PyG Data object
            train_ratio: Fraction of nodes for training
            val_ratio: Fraction of nodes for validation
            seed: Random seed for reproducibility
            
        Returns:
            Data object with train_mask, val_mask, test_mask
        """
        torch.manual_seed(seed)
        
        num_nodes = data.num_nodes
        indices = torch.randperm(num_nodes)
        
        train_size = int(num_nodes * train_ratio)
        val_size = int(num_nodes * val_ratio)
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        train_mask[indices[:train_size]] = True
        val_mask[indices[train_size:train_size + val_size]] = True
        test_mask[indices[train_size + val_size:]] = True
        
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        
        return data
    
    def get_dataset_info(self, name: str) -> DatasetInfo:
        """
        Get metadata information about a dataset.
        
        Args:
            name: Dataset name
            
        Returns:
            DatasetInfo object with dataset metadata
        """
        name = name.lower()
        
        # Load dataset to get actual statistics
        data = self.get_dataset(name)
        
        # Get class names from config or use defaults
        class_names = self._get_class_names(name, data.y.max().item() + 1)
        
        # Determine dataset type
        type_mapping = {
            'cora': 'citation',
            'citeseer': 'citation', 
            'pubmed': 'citation',
            'wikics': 'wikipedia',
            'amazon-photo': 'ecommerce',
            'coauthor-cs': 'coauthorship',
        }
        
        full_names = {
            'cora': 'Cora Citation Network',
            'citeseer': 'CiteSeer Citation Network',
            'pubmed': 'PubMed Citation Network',
            'wikics': 'Wikipedia Computer Science',
            'amazon-photo': 'Amazon Photo Co-purchase Network',
            'coauthor-cs': 'Coauthor Computer Science Network',
        }
        
        return DatasetInfo(
            name=name,
            full_name=full_names.get(name, name),
            dataset_type=type_mapping.get(name, 'unknown'),
            num_classes=data.y.max().item() + 1,
            num_features=data.num_features,
            num_nodes=data.num_nodes,
            num_edges=data.edge_index.size(1),
            class_names=class_names,
            task='node_classification'
        )
    
    def _get_class_names(self, name: str, num_classes: int) -> List[str]:
        """Get class names for a dataset."""
        class_name_mapping = {
            'cora': [
                'Case_Based', 'Genetic_Algorithms', 'Neural_Networks',
                'Probabilistic_Methods', 'Reinforcement_Learning',
                'Rule_Learning', 'Theory'
            ],
            'citeseer': ['Agents', 'AI', 'DB', 'IR', 'ML', 'HCI'],
            'pubmed': [
                'Diabetes_Mellitus_Experimental',
                'Diabetes_Mellitus_Type_1',
                'Diabetes_Mellitus_Type_2'
            ],
            'wikics': [
                'Computational_linguistics', 'Databases', 'Operating_systems',
                'Computer_architecture', 'Computer_security', 'Internet_protocols',
                'Computer_file_systems', 'Distributed_computing_architecture',
                'Web_technology', 'Programming_language_topics'
            ],
            'amazon-photo': [
                'Digital_Cameras', 'Lenses', 'Tripods', 'Flashes',
                'Camera_Accessories', 'Bags', 'Filters', 'Lighting'
            ],
            'coauthor-cs': [
                'AI', 'Algorithms', 'Architecture', 'Bioinformatics', 'Databases',
                'Graphics', 'HCI', 'Information_Retrieval', 'Machine_Learning',
                'Networks', 'NLP', 'Operating_Systems', 'Programming_Languages',
                'Security', 'Theory'
            ],
        }
        
        return class_name_mapping.get(
            name, 
            [f'Class_{i}' for i in range(num_classes)]
        )
    
    def get_dataset_splits(
        self, 
        name: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get train/val/test masks for a dataset.
        
        Args:
            name: Dataset name
            
        Returns:
            Tuple of (train_mask, val_mask, test_mask)
        """
        data = self.get_dataset(name)
        return data.train_mask, data.val_mask, data.test_mask


# Convenience function for quick access
def get_dataset(name: str, data_dir: str = "./data", **kwargs) -> Data:
    """
    Quick function to load a dataset.
    
    Args:
        name: Dataset name
        data_dir: Data directory
        **kwargs: Additional arguments for get_dataset
        
    Returns:
        PyG Data object
    """
    registry = DatasetRegistry(data_dir=data_dir)
    return registry.get_dataset(name, **kwargs)
