"""
Dataset Loader for GXLLM Benchmark

Handles data loading, batching, and preprocessing for graph datasets.
"""

from typing import Optional, Dict, Any, List, Iterator, Tuple
from dataclasses import dataclass

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader, ClusterData, ClusterLoader

from .dataset_registry import DatasetRegistry, DatasetInfo


@dataclass
class BatchData:
    """Container for a batch of graph data."""
    x: Tensor  # Node features
    edge_index: Tensor  # Edge indices
    y: Tensor  # Node labels
    batch_mask: Tensor  # Mask for nodes in this batch
    node_ids: Tensor  # Original node IDs
    
    def to(self, device: torch.device) -> 'BatchData':
        """Move batch to device."""
        return BatchData(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            y=self.y.to(device),
            batch_mask=self.batch_mask.to(device),
            node_ids=self.node_ids.to(device)
        )


class DatasetLoader:
    """
    Unified data loader for graph datasets.
    
    Handles train/val/test splits, mini-batching for large graphs,
    and preprocessing for all registered datasets.
    """
    
    def __init__(
        self,
        dataset_name: str,
        data_dir: str = "./data",
        batch_size: int = -1,  # -1 means full batch
        num_neighbors: Optional[List[int]] = None,
        num_workers: int = 0,
    ):
        """
        Initialize the data loader.
        
        Args:
            dataset_name: Name of dataset to load
            data_dir: Directory containing datasets
            batch_size: Batch size for mini-batching (-1 for full batch)
            num_neighbors: Number of neighbors to sample per layer
            num_workers: Number of data loading workers
        """
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.num_neighbors = num_neighbors or [25, 10]
        self.num_workers = num_workers
        
        # Load dataset
        self.registry = DatasetRegistry(data_dir=data_dir)
        self.data = self.registry.get_dataset(dataset_name)
        self.info = self.registry.get_dataset_info(dataset_name)
        
        # Create loaders for different splits
        self._train_loader = None
        self._val_loader = None
        self._test_loader = None
    
    @property
    def num_features(self) -> int:
        """Number of input features."""
        return self.data.num_features
    
    @property
    def num_classes(self) -> int:
        """Number of output classes."""
        return self.info.num_classes
    
    @property
    def num_nodes(self) -> int:
        """Total number of nodes."""
        return self.data.num_nodes
    
    @property
    def num_edges(self) -> int:
        """Total number of edges."""
        return self.data.edge_index.size(1)
    
    def get_full_data(self) -> Data:
        """
        Get the full graph data.
        
        Returns:
            PyG Data object containing the full graph
        """
        return self.data
    
    def get_split_indices(
        self, 
        split: str = 'train'
    ) -> Tensor:
        """
        Get node indices for a specific split.
        
        Args:
            split: One of 'train', 'val', 'test'
            
        Returns:
            Tensor of node indices
        """
        if split == 'train':
            mask = self.data.train_mask
        elif split == 'val':
            mask = self.data.val_mask
        elif split == 'test':
            mask = self.data.test_mask
        else:
            raise ValueError(f"Unknown split: {split}")
        
        return mask.nonzero(as_tuple=True)[0]
    
    def get_split_data(
        self, 
        split: str = 'train'
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Get features, labels, and mask for a split.
        
        Args:
            split: One of 'train', 'val', 'test'
            
        Returns:
            Tuple of (features, labels, mask)
        """
        if split == 'train':
            mask = self.data.train_mask
        elif split == 'val':
            mask = self.data.val_mask
        elif split == 'test':
            mask = self.data.test_mask
        else:
            raise ValueError(f"Unknown split: {split}")
        
        return self.data.x, self.data.y, mask
    
    def get_neighbor_loader(
        self,
        split: str = 'train',
        batch_size: Optional[int] = None,
        shuffle: bool = True
    ) -> NeighborLoader:
        """
        Get a NeighborLoader for mini-batch training.
        
        Args:
            split: Data split to use
            batch_size: Batch size (overrides instance setting)
            shuffle: Whether to shuffle data
            
        Returns:
            NeighborLoader for the specified split
        """
        batch_size = batch_size or self.batch_size
        if batch_size <= 0:
            batch_size = self.get_split_indices(split).size(0)
        
        input_nodes = self.get_split_indices(split)
        
        return NeighborLoader(
            self.data,
            input_nodes=input_nodes,
            num_neighbors=self.num_neighbors,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers
        )
    
    def train_loader(
        self, 
        batch_size: Optional[int] = None
    ) -> NeighborLoader:
        """Get training data loader."""
        return self.get_neighbor_loader('train', batch_size, shuffle=True)
    
    def val_loader(
        self, 
        batch_size: Optional[int] = None
    ) -> NeighborLoader:
        """Get validation data loader."""
        return self.get_neighbor_loader('val', batch_size, shuffle=False)
    
    def test_loader(
        self, 
        batch_size: Optional[int] = None
    ) -> NeighborLoader:
        """Get test data loader."""
        return self.get_neighbor_loader('test', batch_size, shuffle=False)
    
    def full_batch_iter(self) -> Iterator[Data]:
        """
        Iterator for full-batch training.
        
        Yields:
            The full graph data object
        """
        yield self.data
    
    def get_class_weights(self) -> Tensor:
        """
        Compute class weights for imbalanced datasets.
        
        Returns:
            Tensor of class weights (inverse frequency)
        """
        train_labels = self.data.y[self.data.train_mask]
        class_counts = torch.bincount(train_labels, minlength=self.num_classes)
        
        # Avoid division by zero
        class_counts = class_counts.float() + 1e-6
        
        # Inverse frequency weighting
        weights = 1.0 / class_counts
        weights = weights / weights.sum() * self.num_classes
        
        return weights
    
    def get_node_neighbors(
        self, 
        node_idx: int, 
        num_hops: int = 2
    ) -> Tuple[Tensor, Tensor]:
        """
        Get the k-hop neighborhood of a node.
        
        Args:
            node_idx: Index of the target node
            num_hops: Number of hops to expand
            
        Returns:
            Tuple of (neighbor_node_indices, subgraph_edge_index)
        """
        from torch_geometric.utils import k_hop_subgraph
        
        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx=node_idx,
            num_hops=num_hops,
            edge_index=self.data.edge_index,
            relabel_nodes=False
        )
        
        return subset, edge_index
    
    def get_subgraph(
        self,
        node_indices: Tensor
    ) -> Data:
        """
        Extract a subgraph containing specified nodes.
        
        Args:
            node_indices: Indices of nodes to include
            
        Returns:
            Data object containing the subgraph
        """
        from torch_geometric.utils import subgraph
        
        edge_index, edge_attr = subgraph(
            subset=node_indices,
            edge_index=self.data.edge_index,
            edge_attr=getattr(self.data, 'edge_attr', None),
            relabel_nodes=True
        )
        
        return Data(
            x=self.data.x[node_indices],
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=self.data.y[node_indices]
        )
    
    def to_device(self, device: torch.device) -> Data:
        """
        Move the full dataset to a device.
        
        Args:
            device: Target device
            
        Returns:
            Data object on the specified device
        """
        self.data = self.data.to(device)
        return self.data
    
    def summary(self) -> Dict[str, Any]:
        """
        Get a summary of the dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        return {
            'name': self.dataset_name,
            'full_name': self.info.full_name,
            'type': self.info.dataset_type,
            'num_nodes': self.num_nodes,
            'num_edges': self.num_edges,
            'num_features': self.num_features,
            'num_classes': self.num_classes,
            'train_nodes': self.data.train_mask.sum().item(),
            'val_nodes': self.data.val_mask.sum().item(),
            'test_nodes': self.data.test_mask.sum().item(),
            'class_names': self.info.class_names
        }
    
    def __repr__(self) -> str:
        return (
            f"DatasetLoader(dataset={self.dataset_name}, "
            f"nodes={self.num_nodes}, edges={self.num_edges}, "
            f"features={self.num_features}, classes={self.num_classes})"
        )
