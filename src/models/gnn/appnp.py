"""
APPNP Model

Implementation of APPNP from "Predict then Propagate: Graph Neural Networks
meet Personalized PageRank" (Klicpera et al., 2019).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import APPNP as APPNPConv

from .base_gnn import BaseGNN


class APPNP(BaseGNN):
    """
    Approximate Personalized Propagation of Neural Predictions.
    
    Decouples prediction and propagation for improved performance
    on graph neural networks.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        alpha: float = 0.1,
        K: int = 10,
        cached: bool = False,
        **kwargs
    ):
        """
        Initialize APPNP.
        
        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden layer dimension
            out_channels: Output dimension (num classes)
            num_layers: Number of MLP layers before propagation
            dropout: Dropout rate
            alpha: Teleport probability (restart probability)
            K: Number of propagation steps
            cached: Whether to cache the propagation matrix
        """
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.alpha = alpha
        self.K = K
        self.cached = cached
        
        # Build MLP layers (prediction network)
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # First layer
        self.lins.append(nn.Linear(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.lins.append(nn.Linear(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer
        if num_layers > 1:
            self.lins.append(nn.Linear(hidden_channels, out_channels))
        
        # APPNP propagation layer
        self.prop = APPNPConv(K=K, alpha=alpha, cached=cached)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Graph edges [2, E]
            edge_attr: Edge weights (optional)
            
        Returns:
            Node logits [N, out_channels]
        """
        # MLP prediction
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            
            if self._store_embeddings:
                self._layer_embeddings[i] = x.detach().clone()
            
            x = self.bns[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Final linear layer
        x = self.lins[-1](x)
        
        if self._store_embeddings:
            self._layer_embeddings[len(self.lins) - 1] = x.detach().clone()
        
        # APPNP propagation
        x = self.prop(x, edge_index, edge_attr)
        
        if self._store_embeddings:
            self._layer_embeddings[len(self.lins)] = x.detach().clone()
        
        return x
    
    @property
    def embedding_dim(self) -> int:
        """Return hidden dimension."""
        return self.hidden_channels
    
    def get_pre_propagation_embeddings(
        self,
        x: Tensor,
        edge_index: Tensor
    ) -> Tensor:
        """
        Get embeddings before propagation (after MLP).
        
        Args:
            x: Node features
            edge_index: Edge indices
            
        Returns:
            Pre-propagation node embeddings
        """
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = self.bns[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        return self.lins[-1](x)
    
    def reset_parameters(self):
        """Reset all learnable parameters."""
        for lin in self.lins:
            lin.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.prop.reset_parameters()
