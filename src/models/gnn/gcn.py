"""
Graph Convolutional Network (GCN)

Implementation of GCN from "Semi-Supervised Classification with Graph
Convolutional Networks" (Kipf & Welling, 2017).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCNConv

from .base_gnn import BaseGNN


class GCN(BaseGNN):
    """
    Graph Convolutional Network.
    
    Uses spectral graph convolutions with first-order Chebyshev
    polynomial approximation.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        normalize: bool = True,
        cached: bool = False,
        **kwargs
    ):
        """
        Initialize GCN.
        
        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden layer dimension
            out_channels: Output dimension (num classes)
            num_layers: Number of GCN layers
            dropout: Dropout rate
            normalize: Whether to add self-loops and normalize
            cached: Whether to cache the normalized adjacency
        """
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.normalize = normalize
        self.cached = cached
        
        # Build layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(
            in_channels, 
            hidden_channels,
            normalize=normalize,
            cached=cached
        ))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(
                hidden_channels, 
                hidden_channels,
                normalize=normalize,
                cached=cached
            ))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer
        if num_layers > 1:
            self.convs.append(GCNConv(
                hidden_channels, 
                out_channels,
                normalize=normalize,
                cached=cached
            ))
        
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
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_attr)
            
            if self._store_embeddings:
                self._layer_embeddings[i] = x.detach().clone()
            
            x = self.bns[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Final layer (no activation, no dropout)
        x = self.convs[-1](x, edge_index, edge_attr)
        
        if self._store_embeddings:
            self._layer_embeddings[len(self.convs) - 1] = x.detach().clone()
        
        return x
    
    def reset_parameters(self):
        """Reset all learnable parameters."""
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
