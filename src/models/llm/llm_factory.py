"""
LLM Factory

Factory pattern for creating LLM wrappers with unified interface.
"""

from typing import Dict, Type, List, Optional, Any

from .base_llm import BaseLLM
from .bert_wrapper import BERTWrapper
from .roberta_wrapper import RoBERTaWrapper
from .scibert_wrapper import SciBERTWrapper
from .sentence_bert_wrapper import SentenceBERTWrapper
from .llama_wrapper import LLaMAWrapper


class LLMFactory:
    """
    Factory for creating LLM wrappers.
    
    Provides a unified interface to instantiate any supported LLM.
    """
    
    # Registry of available models
    _MODELS: Dict[str, Dict[str, Any]] = {
        'bert-base-uncased': {
            'class': BERTWrapper,
            'model_name': 'bert-base-uncased',
            'embedding_dim': 768,
        },
        'bert-large-uncased': {
            'class': BERTWrapper,
            'model_name': 'bert-large-uncased',
            'embedding_dim': 1024,
        },
        'distilbert': {
            'class': BERTWrapper,
            'model_name': 'distilbert-base-uncased',
            'embedding_dim': 768,
        },
        'roberta-base': {
            'class': RoBERTaWrapper,
            'model_name': 'roberta-base',
            'embedding_dim': 768,
        },
        'scibert': {
            'class': SciBERTWrapper,
            'model_name': 'allenai/scibert_scivocab_uncased',
            'embedding_dim': 768,
        },
        'sentence-bert': {
            'class': SentenceBERTWrapper,
            'model_name': 'sentence-transformers/all-MiniLM-L6-v2',
            'embedding_dim': 384,
        },
        'sentence-bert-large': {
            'class': SentenceBERTWrapper,
            'model_name': 'sentence-transformers/all-mpnet-base-v2',
            'embedding_dim': 768,
        },
        'llama-2-7b': {
            'class': LLaMAWrapper,
            'model_name': 'meta-llama/Llama-2-7b-hf',
            'embedding_dim': 4096,
            'optional': True,
        },
    }
    
    # Aliases for convenience
    _ALIASES: Dict[str, str] = {
        'bert': 'bert-base-uncased',
        'bert-base': 'bert-base-uncased',
        'bert-large': 'bert-large-uncased',
        'roberta': 'roberta-base',
        'sbert': 'sentence-bert',
        'llama': 'llama-2-7b',
        'llama2': 'llama-2-7b',
    }
    
    @classmethod
    def create(
        cls,
        model_name: str,
        device: Optional[str] = None,
        **kwargs
    ) -> BaseLLM:
        """
        Create an LLM wrapper by name.
        
        Args:
            model_name: Name of the model (see list_models())
            device: Device to use ('cuda', 'cpu', or None for auto)
            **kwargs: Model-specific arguments
            
        Returns:
            Initialized LLM wrapper
            
        Raises:
            ValueError: If model_name is not recognized
        """
        model_name = model_name.lower()
        
        # Resolve aliases
        if model_name in cls._ALIASES:
            model_name = cls._ALIASES[model_name]
        
        if model_name not in cls._MODELS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Available models: {cls.list_models()}"
            )
        
        config = cls._MODELS[model_name]
        wrapper_class = config['class']
        hf_model_name = config['model_name']
        
        return wrapper_class(
            model_name=hf_model_name,
            device=device,
            **kwargs
        )
    
    @classmethod
    def list_models(cls) -> List[str]:
        """
        List all available model names.
        
        Returns:
            List of model names
        """
        return list(cls._MODELS.keys())
    
    @classmethod
    def list_core_models(cls) -> List[str]:
        """
        List core models (excluding optional ones like LLaMA).
        
        Returns:
            List of core model names
        """
        return [
            name for name, config in cls._MODELS.items()
            if not config.get('optional', False)
        ]
    
    @classmethod
    def get_model_info(cls, model_name: str) -> Dict[str, Any]:
        """
        Get information about a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with model information
        """
        model_name = model_name.lower()
        
        if model_name in cls._ALIASES:
            model_name = cls._ALIASES[model_name]
        
        if model_name not in cls._MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        return cls._MODELS[model_name].copy()
    
    @classmethod
    def get_embedding_dim(cls, model_name: str) -> int:
        """
        Get the embedding dimension for a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Embedding dimension
        """
        info = cls.get_model_info(model_name)
        return info['embedding_dim']
    
    @classmethod
    def register_model(
        cls,
        name: str,
        wrapper_class: Type[BaseLLM],
        huggingface_name: str,
        embedding_dim: int,
        optional: bool = False
    ):
        """
        Register a new model type.
        
        Args:
            name: Name for the model
            wrapper_class: Wrapper class (must inherit from BaseLLM)
            huggingface_name: HuggingFace model identifier
            embedding_dim: Embedding dimension
            optional: Whether this is an optional model
        """
        if not issubclass(wrapper_class, BaseLLM):
            raise TypeError(f"Wrapper class must inherit from BaseLLM")
        
        cls._MODELS[name.lower()] = {
            'class': wrapper_class,
            'model_name': huggingface_name,
            'embedding_dim': embedding_dim,
            'optional': optional,
        }
