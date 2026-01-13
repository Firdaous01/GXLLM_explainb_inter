"""
Base GNN Model

Abstract base class defining the interface for all GNN models in the benchmark.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data


class BaseGNN(nn.Module, ABC):
    """
    Abstract base class for GNN models.
    
    All GNN implementations must inherit from this class and implement
    the required methods for embedding extraction and computation graph retrieval.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        **kwargs
    ):
        """
        Initialize the base GNN.
        
        Args:
            in_channels: Number of input features
            hidden_channels: Number of hidden units
            out_channels: Number of output classes
            num_layers: Number of GNN layers
            dropout: Dropout rate
            **kwargs: Additional model-specific arguments
        """
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout_rate = dropout
        
        # Store intermediate embeddings during forward pass
        self._layer_embeddings: Dict[int, Tensor] = {}
        self._store_embeddings = False
    
    @abstractmethod
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None
    ) -> Tensor:
        """
        Forward pass through the GNN.
        
        Args:
            x: Node feature matrix [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Optional edge attributes
            
        Returns:
            Output tensor [num_nodes, out_channels]
        """
        pass
    
    @property
    def embedding_dim(self) -> int:
        """
        Get the dimension of node embeddings.
        
        Returns:
            Embedding dimension (typically hidden_channels)
        """
        return self.hidden_channels
    
    def enable_embedding_storage(self, enable: bool = True):
        """Enable or disable storage of intermediate embeddings."""
        self._store_embeddings = enable
        if not enable:
            self._layer_embeddings.clear()
    
    def get_embeddings(
        self,
        x: Tensor,
        edge_index: Tensor,
        layer: int = -1,
        edge_attr: Optional[Tensor] = None
    ) -> Tensor:
        """
        Get embeddings from a specific layer.
        
        Args:
            x: Node features
            edge_index: Edge indices
            layer: Layer index (-1 for last layer before classifier)
            edge_attr: Optional edge attributes
            
        Returns:
            Node embeddings from the specified layer
        """
        # Enable embedding storage and run forward pass
        self.enable_embedding_storage(True)
        _ = self.forward(x, edge_index, edge_attr)
        self.enable_embedding_storage(False)
        
        # Get the requested layer
        if layer == -1:
            layer = max(self._layer_embeddings.keys())
        
        if layer not in self._layer_embeddings:
            raise ValueError(
                f"Layer {layer} not found. Available: {list(self._layer_embeddings.keys())}"
            )
        
        return self._layer_embeddings[layer]
    
    def get_all_layer_embeddings(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None
    ) -> Dict[int, Tensor]:
        """
        Get embeddings from all layers.
        
        Args:
            x: Node features
            edge_index: Edge indices
            edge_attr: Optional edge attributes
            
        Returns:
            Dictionary mapping layer index to embeddings
        """
        self.enable_embedding_storage(True)
        _ = self.forward(x, edge_index, edge_attr)
        self.enable_embedding_storage(False)
        
        return dict(self._layer_embeddings)
    
    def get_computation_graph(
        self,
        node_idx: int,
        edge_index: Tensor,
        num_hops: Optional[int] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Get the computation graph for a target node.
        
        The computation graph includes all nodes that influence the
        representation of the target node after num_hops message passing.
        
        Args:
            node_idx: Index of the target node
            edge_index: Graph edge indices
            num_hops: Number of hops (defaults to num_layers)
            
        Returns:
            Tuple of (node_subset, subgraph_edge_index, node_mapping)
            - node_subset: Indices of nodes in the computation graph
            - subgraph_edge_index: Edges within the subgraph
            - node_mapping: Mapping from original to subgraph indices
        """
        from torch_geometric.utils import k_hop_subgraph
        
        if num_hops is None:
            num_hops = self.num_layers
        
        subset, subgraph_edge_index, mapping, _ = k_hop_subgraph(
            node_idx=node_idx,
            num_hops=num_hops,
            edge_index=edge_index,
            relabel_nodes=True
        )
        
        return subset, subgraph_edge_index, mapping
    
    def get_node_prediction(
        self,
        x: Tensor,
        edge_index: Tensor,
        node_idx: int,
        edge_attr: Optional[Tensor] = None
    ) -> Tuple[int, Tensor]:
        """
        Get prediction for a specific node.
        
        Args:
            x: Node features
            edge_index: Edge indices
            node_idx: Target node index
            edge_attr: Optional edge attributes
            
        Returns:
            Tuple of (predicted_class, class_probabilities)
        """
        self.eval()
        with torch.no_grad():
            out = self.forward(x, edge_index, edge_attr)
            probs = torch.softmax(out[node_idx], dim=0)
            pred = probs.argmax().item()
        
        return pred, probs
    
    def reset_parameters(self):
        """Reset model parameters."""
        for module in self.modules():
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()
    
    def count_parameters(self) -> int:
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def summary(self) -> Dict[str, Any]:
        """Get model summary."""
        return {
            'model_type': self.__class__.__name__,
            'in_channels': self.in_channels,
            'hidden_channels': self.hidden_channels,
            'out_channels': self.out_channels,
            'num_layers': self.num_layers,
            'dropout': self.dropout_rate,
            'embedding_dim': self.embedding_dim,
            'num_parameters': self.count_parameters()
        }
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"in={self.in_channels}, hidden={self.hidden_channels}, "
            f"out={self.out_channels}, layers={self.num_layers})"
        )
