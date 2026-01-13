"""
Graph Attention Network (GAT)

Implementation of GAT from "Graph Attention Networks" (Veličković et al., 2018).
Includes attention weight extraction for explainability.
"""

from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv

from .base_gnn import BaseGNN


class GAT(BaseGNN):
    """
    Graph Attention Network.
    
    Uses attention mechanisms to weigh neighbor contributions.
    Supports multi-head attention and attention weight extraction.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 8,
        dropout: float = 0.6,
        attention_dropout: float = 0.6,
        concat: bool = True,
        **kwargs
    ):
        """
        Initialize GAT.
        
        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden layer dimension (per head)
            out_channels: Output dimension (num classes)
            num_layers: Number of GAT layers
            heads: Number of attention heads
            dropout: Dropout rate
            attention_dropout: Dropout rate for attention weights
            concat: Whether to concatenate heads (True) or average (False)
        """
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.heads = heads
        self.attention_dropout = attention_dropout
        self.concat = concat
        
        # Store attention weights
        self._attention_weights: Dict[int, Tuple[Tensor, Tensor]] = {}
        self._store_attention = False
        
        # Build layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # First layer
        self.convs.append(GATConv(
            in_channels,
            hidden_channels,
            heads=heads,
            dropout=attention_dropout,
            concat=concat
        ))
        
        first_out = hidden_channels * heads if concat else hidden_channels
        self.bns.append(nn.BatchNorm1d(first_out))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(
                first_out,
                hidden_channels,
                heads=heads,
                dropout=attention_dropout,
                concat=concat
            ))
            self.bns.append(nn.BatchNorm1d(first_out))
        
        # Output layer (single head, no concat)
        if num_layers > 1:
            self.convs.append(GATConv(
                first_out,
                out_channels,
                heads=1,
                concat=False,
                dropout=attention_dropout
            ))
        
        self.dropout = nn.Dropout(dropout)
    
    @property
    def embedding_dim(self) -> int:
        """Embedding dimension (hidden_channels * heads if concat)."""
        return self.hidden_channels * self.heads if self.concat else self.hidden_channels
    
    def enable_attention_storage(self, enable: bool = True):
        """Enable or disable storage of attention weights."""
        self._store_attention = enable
        if not enable:
            self._attention_weights.clear()
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        return_attention: bool = False
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Graph edges [2, E]
            edge_attr: Edge weights (optional)
            return_attention: Whether to return attention weights
            
        Returns:
            Node logits [N, out_channels]
        """
        for i, conv in enumerate(self.convs[:-1]):
            if self._store_attention or return_attention:
                x, (edge_index_out, attention) = conv(
                    x, edge_index, 
                    return_attention_weights=True
                )
                if self._store_attention:
                    self._attention_weights[i] = (edge_index_out, attention.detach())
            else:
                x = conv(x, edge_index)
            
            if self._store_embeddings:
                self._layer_embeddings[i] = x.detach().clone()
            
            x = self.bns[i](x)
            x = F.elu(x)
            x = self.dropout(x)
        
        # Final layer
        if self._store_attention or return_attention:
            x, (edge_index_out, attention) = self.convs[-1](
                x, edge_index,
                return_attention_weights=True
            )
            if self._store_attention:
                self._attention_weights[len(self.convs) - 1] = (edge_index_out, attention.detach())
        else:
            x = self.convs[-1](x, edge_index)
        
        if self._store_embeddings:
            self._layer_embeddings[len(self.convs) - 1] = x.detach().clone()
        
        return x
    
    def get_attention_weights(
        self,
        x: Tensor,
        edge_index: Tensor,
        layer: int = -1
    ) -> Tuple[Tensor, Tensor]:
        """
        Get attention weights from a specific layer.
        
        Args:
            x: Node features
            edge_index: Edge indices
            layer: Layer index (-1 for last layer)
            
        Returns:
            Tuple of (edge_index, attention_weights)
        """
        self.enable_attention_storage(True)
        _ = self.forward(x, edge_index)
        self.enable_attention_storage(False)
        
        if layer == -1:
            layer = max(self._attention_weights.keys())
        
        if layer not in self._attention_weights:
            raise ValueError(
                f"Layer {layer} not found. Available: {list(self._attention_weights.keys())}"
            )
        
        return self._attention_weights[layer]
    
    def get_all_attention_weights(
        self,
        x: Tensor,
        edge_index: Tensor
    ) -> Dict[int, Tuple[Tensor, Tensor]]:
        """
        Get attention weights from all layers.
        
        Args:
            x: Node features
            edge_index: Edge indices
            
        Returns:
            Dictionary mapping layer index to (edge_index, attention_weights)
        """
        self.enable_attention_storage(True)
        _ = self.forward(x, edge_index)
        self.enable_attention_storage(False)
        
        return dict(self._attention_weights)
    
    def get_node_attention_scores(
        self,
        x: Tensor,
        edge_index: Tensor,
        node_idx: int,
        layer: int = -1
    ) -> Tuple[Tensor, Tensor]:
        """
        Get attention scores for edges connected to a specific node.
        
        Args:
            x: Node features
            edge_index: Edge indices
            node_idx: Target node index
            layer: Layer to extract from
            
        Returns:
            Tuple of (neighbor_indices, attention_scores)
        """
        edge_idx, attention = self.get_attention_weights(x, edge_index, layer)
        
        # Find edges where node_idx is the target
        target_mask = edge_idx[1] == node_idx
        source_nodes = edge_idx[0][target_mask]
        scores = attention[target_mask]
        
        # Average across heads if multi-head
        if scores.dim() > 1:
            scores = scores.mean(dim=1)
        
        return source_nodes, scores
    
    def reset_parameters(self):
        """Reset all learnable parameters."""
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
