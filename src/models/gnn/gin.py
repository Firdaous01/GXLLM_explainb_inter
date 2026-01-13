"""
Graph Isomorphism Network (GIN)

Implementation of GIN from "How Powerful are Graph Neural Networks?"
(Xu et al., 2019).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GINConv, MLP

from .base_gnn import BaseGNN


class GIN(BaseGNN):
    """
    Graph Isomorphism Network.
    
    Uses injective aggregation functions for maximum expressive power.
    As powerful as the Weisfeiler-Leman graph isomorphism test.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        train_eps: bool = True,
        mlp_layers: int = 2,
        **kwargs
    ):
        """
        Initialize GIN.
        
        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden layer dimension
            out_channels: Output dimension (num classes)
            num_layers: Number of GIN layers
            dropout: Dropout rate
            train_eps: Whether to train the epsilon parameter
            mlp_layers: Number of layers in each MLP
        """
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.train_eps = train_eps
        self.mlp_layers = mlp_layers
        
        # Build layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # First layer
        mlp1 = self._make_mlp(in_channels, hidden_channels)
        self.convs.append(GINConv(mlp1, train_eps=train_eps))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            mlp = self._make_mlp(hidden_channels, hidden_channels)
            self.convs.append(GINConv(mlp, train_eps=train_eps))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer
        if num_layers > 1:
            mlp_out = self._make_mlp(hidden_channels, out_channels)
            self.convs.append(GINConv(mlp_out, train_eps=train_eps))
        
        self.dropout = nn.Dropout(dropout)
    
    def _make_mlp(self, in_dim: int, out_dim: int) -> nn.Module:
        """Create an MLP for the GIN layer."""
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
    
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
            edge_attr: Not used (for API consistency)
            
        Returns:
            Node logits [N, out_channels]
        """
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            
            if self._store_embeddings:
                self._layer_embeddings[i] = x.detach().clone()
            
            x = self.bns[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Final layer
        x = self.convs[-1](x, edge_index)
        
        if self._store_embeddings:
            self._layer_embeddings[len(self.convs) - 1] = x.detach().clone()
        
        return x
    
    def reset_parameters(self):
        """Reset all learnable parameters."""
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
