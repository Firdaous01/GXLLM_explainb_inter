"""
Explainer Factory

Factory pattern for creating explainer instances.
"""

from typing import Dict, Type, List, Optional, Any

import torch.nn as nn
from torch_geometric.data import Data

from .base_explainer import BaseExplainer
from .gxllm_explainer import GXLLMExplainer
from .gnn_explainer_baseline import GNNExplainerBaseline
from .pg_explainer_baseline import PGExplainerBaseline
from .random_explainer import RandomExplainer, AttentionExplainer, NodeOnlyExplainer


class ExplainerFactory:
    """
    Factory for creating explainer instances.
    
    Provides a unified interface to instantiate any supported explainer.
    """
    
    # Registry of available explainers
    _EXPLAINERS: Dict[str, Type[BaseExplainer]] = {
        'gxllm': GXLLMExplainer,
        'gnnexplainer': GNNExplainerBaseline,
        'pgexplainer': PGExplainerBaseline,
        'random': RandomExplainer,
        'attention': AttentionExplainer,
        'node_only': NodeOnlyExplainer,
        'nodeonly': NodeOnlyExplainer,  # Alias
    }
    
    # Default configurations
    _DEFAULTS: Dict[str, Dict[str, Any]] = {
        'gxllm': {
            'num_hops': 2,
            'top_k_nodes': 10,
            'use_soft_prompts': True,
            'use_generation': False,
        },
        'gnnexplainer': {
            'num_hops': 2,
            'top_k_nodes': 10,
            'epochs': 200,
            'lr': 0.01,
        },
        'pgexplainer': {
            'num_hops': 2,
            'top_k_nodes': 10,
            'epochs': 30,
            'lr': 0.003,
        },
        'random': {
            'num_hops': 2,
            'top_k_nodes': 10,
            'seed': 42,
        },
        'attention': {
            'num_hops': 2,
            'top_k_nodes': 10,
            'attention_layer': -1,
        },
        'node_only': {
            'num_hops': 2,
            'top_k_nodes': 10,
        },
    }
    
    @classmethod
    def create(
        cls,
        explainer_type: str,
        model: nn.Module,
        data: Data,
        **kwargs
    ) -> BaseExplainer:
        """
        Create an explainer by type.
        
        Args:
            explainer_type: Type of explainer
            model: GNN model to explain
            data: Graph data
            **kwargs: Explainer-specific arguments
            
        Returns:
            Initialized explainer
            
        Raises:
            ValueError: If explainer_type is not recognized
        """
        explainer_type = explainer_type.lower()
        
        if explainer_type not in cls._EXPLAINERS:
            raise ValueError(
                f"Unknown explainer: {explainer_type}. "
                f"Available: {cls.list_explainers()}"
            )
        
        # Get defaults
        defaults_key = 'node_only' if explainer_type == 'nodeonly' else explainer_type
        config = cls._DEFAULTS.get(defaults_key, {}).copy()
        config.update(kwargs)
        
        explainer_class = cls._EXPLAINERS[explainer_type]
        return explainer_class(model=model, data=data, **config)
    
    @classmethod
    def create_gxllm(
        cls,
        model: nn.Module,
        data: Data,
        projector: nn.Module,
        llm_wrapper,
        text_generator,
        **kwargs
    ) -> GXLLMExplainer:
        """
        Create GXLLM explainer with required components.
        
        Args:
            model: GNN model
            data: Graph data
            projector: Embedding projector
            llm_wrapper: LLM wrapper
            text_generator: Text generator
            **kwargs: Additional arguments
            
        Returns:
            Initialized GXLLM explainer
        """
        config = cls._DEFAULTS['gxllm'].copy()
        config.update(kwargs)
        
        return GXLLMExplainer(
            model=model,
            data=data,
            projector=projector,
            llm_wrapper=llm_wrapper,
            text_generator=text_generator,
            **config
        )
    
    @classmethod
    def list_explainers(cls) -> List[str]:
        """
        List all available explainer types.
        
        Returns:
            List of explainer type names
        """
        return ['gxllm', 'gnnexplainer', 'pgexplainer', 'random', 'attention', 'node_only']
    
    @classmethod
    def list_baselines(cls) -> List[str]:
        """
        List baseline explainers (excluding GXLLM).
        
        Returns:
            List of baseline explainer names
        """
        return ['gnnexplainer', 'pgexplainer', 'random', 'attention', 'node_only']
    
    @classmethod
    def get_default_config(cls, explainer_type: str) -> Dict[str, Any]:
        """
        Get default configuration for an explainer.
        
        Args:
            explainer_type: Type of explainer
            
        Returns:
            Dictionary of default parameters
        """
        explainer_type = explainer_type.lower()
        if explainer_type == 'nodeonly':
            explainer_type = 'node_only'
        return cls._DEFAULTS.get(explainer_type, {}).copy()
