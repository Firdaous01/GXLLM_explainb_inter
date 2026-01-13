"""
Attention Projector

Projects GNN embeddings to LLM space using cross-attention mechanism.
"""

from typing import Optional
import math

import torch
import torch.nn as nn
from torch import Tensor


class AttentionProjector(nn.Module):
    """
    Cross-attention based projector for mapping GNN embeddings to LLM space.
    
    Uses learnable query tokens that attend to GNN embeddings to produce
    soft tokens for the LLM.
    """
    
    def __init__(
        self,
        gnn_dim: int,
        llm_dim: int,
        num_soft_tokens: int = 5,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        **kwargs
    ):
        """
        Initialize attention projector.
        
        Args:
            gnn_dim: GNN embedding dimension
            llm_dim: LLM embedding dimension
            num_soft_tokens: Number of learnable query tokens
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
        """
        super().__init__()
        
        self.gnn_dim = gnn_dim
        self.llm_dim = llm_dim
        self.num_soft_tokens = num_soft_tokens
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Project GNN embeddings to LLM dimension for attention
        self.gnn_proj = nn.Linear(gnn_dim, llm_dim)
        
        # Learnable query tokens
        self.query_tokens = nn.Parameter(
            torch.randn(1, num_soft_tokens, llm_dim) * 0.02
        )
        
        # Cross-attention layers
        self.cross_attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=llm_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            for _ in range(num_layers)
        ])
        
        # Feed-forward layers
        self.ff_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(llm_dim, llm_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(llm_dim * 4, llm_dim),
                nn.Dropout(dropout)
            )
            for _ in range(num_layers)
        ])
        
        # Layer norms
        self.attn_norms = nn.ModuleList([
            nn.LayerNorm(llm_dim) for _ in range(num_layers)
        ])
        self.ff_norms = nn.ModuleList([
            nn.LayerNorm(llm_dim) for _ in range(num_layers)
        ])
        
        self.output_norm = nn.LayerNorm(llm_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self, 
        gnn_embeddings: Tensor,
        return_attention: bool = False
    ) -> Tensor:
        """
        Project GNN embeddings to LLM space using cross-attention.
        
        Args:
            gnn_embeddings: GNN embeddings [batch, gnn_dim] or [batch, num_nodes, gnn_dim]
            return_attention: Whether to return attention weights
            
        Returns:
            Soft token embeddings [batch, num_soft_tokens, llm_dim]
        """
        # Handle single node embeddings
        if gnn_embeddings.dim() == 2:
            # [batch, gnn_dim] -> [batch, 1, gnn_dim]
            gnn_embeddings = gnn_embeddings.unsqueeze(1)
        
        batch_size = gnn_embeddings.size(0)
        
        # Project GNN embeddings to LLM dimension
        # [batch, num_nodes, gnn_dim] -> [batch, num_nodes, llm_dim]
        kv = self.gnn_proj(gnn_embeddings)
        
        # Expand query tokens for batch
        # [1, num_soft_tokens, llm_dim] -> [batch, num_soft_tokens, llm_dim]
        queries = self.query_tokens.expand(batch_size, -1, -1)
        
        attention_weights = []
        
        # Apply cross-attention layers
        for i in range(self.num_layers):
            # Cross-attention
            attn_out, attn_weights = self.cross_attention_layers[i](
                query=queries,
                key=kv,
                value=kv,
                need_weights=return_attention
            )
            
            if return_attention:
                attention_weights.append(attn_weights)
            
            # Residual connection and layer norm
            queries = self.attn_norms[i](queries + attn_out)
            
            # Feed-forward
            ff_out = self.ff_layers[i](queries)
            queries = self.ff_norms[i](queries + ff_out)
        
        output = self.output_norm(queries)
        
        if return_attention:
            return output, attention_weights
        return output
    
    def forward_with_context(
        self,
        target_embedding: Tensor,
        context_embeddings: Tensor
    ) -> Tensor:
        """
        Project target embedding with context from neighbors.
        
        Args:
            target_embedding: Target node embedding [gnn_dim]
            context_embeddings: Context node embeddings [num_context, gnn_dim]
            
        Returns:
            Soft token embeddings [num_soft_tokens, llm_dim]
        """
        # Combine target and context
        all_embeddings = torch.cat([
            target_embedding.unsqueeze(0),
            context_embeddings
        ], dim=0)
        
        # Add batch dimension and forward
        output = self.forward(all_embeddings.unsqueeze(0))
        
        return output.squeeze(0)
    
    @property
    def output_dim(self) -> int:
        """Output dimension per soft token."""
        return self.llm_dim
    
    def summary(self) -> dict:
        """Get projector summary."""
        return {
            'type': 'Attention',
            'gnn_dim': self.gnn_dim,
            'llm_dim': self.llm_dim,
            'num_soft_tokens': self.num_soft_tokens,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'num_parameters': sum(p.numel() for p in self.parameters())
        }
