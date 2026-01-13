"""
MLP Projector

Projects GNN embeddings to LLM embedding space using MLP.
"""

from typing import List, Optional

import torch
import torch.nn as nn
from torch import Tensor


class MLPProjector(nn.Module):
    """
    MLP-based projector for mapping GNN embeddings to LLM space.
    
    Projects [batch, gnn_dim] embeddings to [batch, num_soft_tokens, llm_dim]
    for use as soft prompts in LLMs.
    """
    
    def __init__(
        self,
        gnn_dim: int,
        llm_dim: int,
        hidden_dims: Optional[List[int]] = None,
        num_soft_tokens: int = 5,
        dropout: float = 0.1,
        activation: str = 'gelu',
        layer_norm: bool = True,
        **kwargs
    ):
        """
        Initialize MLP projector.
        
        Args:
            gnn_dim: GNN embedding dimension
            llm_dim: LLM embedding dimension
            hidden_dims: Hidden layer dimensions (default: [512, 512])
            num_soft_tokens: Number of soft tokens to generate
            dropout: Dropout rate
            activation: Activation function ('gelu', 'relu', 'tanh')
            layer_norm: Whether to use layer normalization
        """
        super().__init__()
        
        self.gnn_dim = gnn_dim
        self.llm_dim = llm_dim
        self.num_soft_tokens = num_soft_tokens
        self.hidden_dims = hidden_dims or [512, 512]
        
        # Activation function
        activations = {
            'gelu': nn.GELU(),
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'silu': nn.SiLU(),
        }
        self.activation = activations.get(activation.lower(), nn.GELU())
        
        # Build MLP layers
        layers = []
        prev_dim = gnn_dim
        
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # Output projection to [num_soft_tokens, llm_dim]
        self.output_proj = nn.Linear(
            prev_dim, 
            num_soft_tokens * llm_dim
        )
        
        # Optional output layer norm
        if layer_norm:
            self.output_norm = nn.LayerNorm(llm_dim)
        else:
            self.output_norm = nn.Identity()
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier/Glorot initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, gnn_embeddings: Tensor) -> Tensor:
        """
        Project GNN embeddings to LLM space.
        
        Args:
            gnn_embeddings: GNN embeddings [batch, gnn_dim]
            
        Returns:
            Soft token embeddings [batch, num_soft_tokens, llm_dim]
        """
        batch_size = gnn_embeddings.size(0)
        
        # MLP transformation
        hidden = self.mlp(gnn_embeddings)
        
        # Project to output space
        output = self.output_proj(hidden)
        
        # Reshape to [batch, num_soft_tokens, llm_dim]
        output = output.view(batch_size, self.num_soft_tokens, self.llm_dim)
        
        # Apply layer norm
        output = self.output_norm(output)
        
        return output
    
    def get_single_embedding(self, gnn_embedding: Tensor) -> Tensor:
        """
        Get projected embedding for a single node.
        
        Args:
            gnn_embedding: Single GNN embedding [gnn_dim]
            
        Returns:
            Soft token embeddings [num_soft_tokens, llm_dim]
        """
        return self.forward(gnn_embedding.unsqueeze(0)).squeeze(0)
    
    def get_average_embedding(self, gnn_embeddings: Tensor) -> Tensor:
        """
        Get averaged projected embedding.
        
        Args:
            gnn_embeddings: GNN embeddings [batch, gnn_dim]
            
        Returns:
            Averaged embedding [llm_dim]
        """
        projected = self.forward(gnn_embeddings)
        # Average across batch and soft tokens
        return projected.mean(dim=(0, 1))
    
    @property
    def output_dim(self) -> int:
        """Output dimension per soft token."""
        return self.llm_dim
    
    def summary(self) -> dict:
        """Get projector summary."""
        return {
            'type': 'MLP',
            'gnn_dim': self.gnn_dim,
            'llm_dim': self.llm_dim,
            'hidden_dims': self.hidden_dims,
            'num_soft_tokens': self.num_soft_tokens,
            'num_parameters': sum(p.numel() for p in self.parameters())
        }
