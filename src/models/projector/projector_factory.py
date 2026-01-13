"""
Projector Factory

Factory pattern for creating embedding projectors.
"""

from typing import Dict, Type, List, Optional, Any

import torch.nn as nn

from .mlp_projector import MLPProjector
from .attention_projector import AttentionProjector


class ProjectorFactory:
    """
    Factory for creating embedding projectors.
    
    Provides a unified interface to instantiate projector modules.
    """
    
    # Registry of available projectors
    _PROJECTORS: Dict[str, Type[nn.Module]] = {
        'mlp': MLPProjector,
        'attention': AttentionProjector,
        'cross_attention': AttentionProjector,  # Alias
    }
    
    # Default configurations
    _DEFAULTS: Dict[str, Dict[str, Any]] = {
        'mlp': {
            'hidden_dims': [512, 512],
            'num_soft_tokens': 5,
            'dropout': 0.1,
            'activation': 'gelu',
        },
        'attention': {
            'num_soft_tokens': 5,
            'num_heads': 8,
            'num_layers': 2,
            'dropout': 0.1,
        },
    }
    
    @classmethod
    def create(
        cls,
        projector_type: str,
        gnn_dim: int,
        llm_dim: int,
        **kwargs
    ) -> nn.Module:
        """
        Create a projector by type.
        
        Args:
            projector_type: Type of projector ('mlp', 'attention')
            gnn_dim: GNN embedding dimension
            llm_dim: LLM embedding dimension
            **kwargs: Projector-specific arguments
            
        Returns:
            Initialized projector module
            
        Raises:
            ValueError: If projector_type is not recognized
        """
        projector_type = projector_type.lower()
        
        if projector_type not in cls._PROJECTORS:
            raise ValueError(
                f"Unknown projector type: {projector_type}. "
                f"Available: {cls.list_projectors()}"
            )
        
        # Get defaults (handle alias)
        defaults_key = 'attention' if projector_type == 'cross_attention' else projector_type
        config = cls._DEFAULTS.get(defaults_key, {}).copy()
        config.update(kwargs)
        
        projector_class = cls._PROJECTORS[projector_type]
        return projector_class(
            gnn_dim=gnn_dim,
            llm_dim=llm_dim,
            **config
        )
    
    @classmethod
    def list_projectors(cls) -> List[str]:
        """
        List all available projector types.
        
        Returns:
            List of projector type names
        """
        return ['mlp', 'attention']
    
    @classmethod
    def get_default_config(cls, projector_type: str) -> Dict[str, Any]:
        """
        Get default configuration for a projector type.
        
        Args:
            projector_type: Type of projector
            
        Returns:
            Dictionary of default hyperparameters
        """
        projector_type = projector_type.lower()
        if projector_type == 'cross_attention':
            projector_type = 'attention'
        return cls._DEFAULTS.get(projector_type, {}).copy()
