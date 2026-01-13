"""
GNN Factory

Factory pattern for creating GNN models with unified interface.
"""

from typing import Dict, Type, List, Optional, Any

from .base_gnn import BaseGNN
from .gcn import GCN
from .gat import GAT
from .graphsage import GraphSAGE
from .gin import GIN
from .appnp import APPNP


class GNNFactory:
    """
    Factory for creating GNN models.
    
    Provides a unified interface to instantiate any supported GNN architecture.
    """
    
    # Registry of available models
    _MODELS: Dict[str, Type[BaseGNN]] = {
        'gcn': GCN,
        'gat': GAT,
        'graphsage': GraphSAGE,
        'sage': GraphSAGE,  # Alias
        'gin': GIN,
        'appnp': APPNP,
    }
    
    # Default hyperparameters for each model
    _DEFAULTS: Dict[str, Dict[str, Any]] = {
        'gcn': {
            'hidden_channels': 64,
            'num_layers': 2,
            'dropout': 0.5,
            'normalize': True,
        },
        'gat': {
            'hidden_channels': 64,
            'num_layers': 2,
            'heads': 8,
            'dropout': 0.6,
            'attention_dropout': 0.6,
        },
        'graphsage': {
            'hidden_channels': 64,
            'num_layers': 2,
            'dropout': 0.5,
            'aggregator': 'mean',
        },
        'gin': {
            'hidden_channels': 64,
            'num_layers': 2,
            'dropout': 0.5,
            'train_eps': True,
        },
        'appnp': {
            'hidden_channels': 64,
            'num_layers': 2,
            'dropout': 0.5,
            'alpha': 0.1,
            'K': 10,
        },
    }
    
    @classmethod
    def create(
        cls,
        model_name: str,
        in_channels: int,
        out_channels: int,
        **kwargs
    ) -> BaseGNN:
        """
        Create a GNN model by name.
        
        Args:
            model_name: Name of the model ('gcn', 'gat', 'graphsage', 'gin', 'appnp')
            in_channels: Number of input features
            out_channels: Number of output classes
            **kwargs: Model-specific arguments (override defaults)
            
        Returns:
            Initialized GNN model
            
        Raises:
            ValueError: If model_name is not recognized
        """
        model_name = model_name.lower()
        
        if model_name not in cls._MODELS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Available models: {cls.list_models()}"
            )
        
        # Merge defaults with provided kwargs
        # Map 'sage' to 'graphsage' for defaults
        defaults_key = 'graphsage' if model_name == 'sage' else model_name
        config = cls._DEFAULTS.get(defaults_key, {}).copy()
        config.update(kwargs)
        
        model_class = cls._MODELS[model_name]
        return model_class(
            in_channels=in_channels,
            out_channels=out_channels,
            **config
        )
    
    @classmethod
    def list_models(cls) -> List[str]:
        """
        List all available model names.
        
        Returns:
            List of model names
        """
        # Return unique model names (excluding aliases)
        return ['gcn', 'gat', 'graphsage', 'gin', 'appnp']
    
    @classmethod
    def get_model_class(cls, model_name: str) -> Type[BaseGNN]:
        """
        Get the model class for a given name.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Model class
        """
        model_name = model_name.lower()
        if model_name not in cls._MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        return cls._MODELS[model_name]
    
    @classmethod
    def get_default_config(cls, model_name: str) -> Dict[str, Any]:
        """
        Get default configuration for a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary of default hyperparameters
        """
        model_name = model_name.lower()
        if model_name == 'sage':
            model_name = 'graphsage'
        return cls._DEFAULTS.get(model_name, {}).copy()
    
    @classmethod
    def register_model(
        cls,
        name: str,
        model_class: Type[BaseGNN],
        defaults: Optional[Dict[str, Any]] = None
    ):
        """
        Register a new model type.
        
        Args:
            name: Name for the model
            model_class: Model class (must inherit from BaseGNN)
            defaults: Default hyperparameters
        """
        if not issubclass(model_class, BaseGNN):
            raise TypeError(f"Model class must inherit from BaseGNN")
        
        cls._MODELS[name.lower()] = model_class
        if defaults:
            cls._DEFAULTS[name.lower()] = defaults
