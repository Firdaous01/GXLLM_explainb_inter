"""
Base LLM Wrapper

Abstract base class defining the interface for all LLM wrappers.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Union

import torch
from torch import Tensor


class BaseLLM(ABC):
    """
    Abstract base class for LLM wrappers.
    
    Provides a unified interface for text embedding generation
    and optional text generation capabilities.
    """
    
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        max_length: int = 512,
        **kwargs
    ):
        """
        Initialize the LLM wrapper.
        
        Args:
            model_name: Name/path of the model
            device: Device to use ('cuda', 'cpu', or None for auto)
            max_length: Maximum sequence length
            **kwargs: Additional model-specific arguments
        """
        self.model_name = model_name
        self.max_length = max_length
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = None
        self.tokenizer = None
        self._is_loaded = False
    
    @abstractmethod
    def load_model(self):
        """
        Load the model and tokenizer.
        
        Must be implemented by subclasses to load the specific model.
        """
        pass
    
    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """
        Get the dimension of text embeddings.
        
        Returns:
            Embedding dimension
        """
        pass
    
    @abstractmethod
    def get_text_embedding(
        self,
        text: str,
        pooling: str = 'cls'
    ) -> Tensor:
        """
        Get embedding for a single text.
        
        Args:
            text: Input text string
            pooling: Pooling strategy ('cls', 'mean', 'max', 'last')
            
        Returns:
            Text embedding tensor [embedding_dim]
        """
        pass
    
    def get_batch_embeddings(
        self,
        texts: List[str],
        pooling: str = 'cls',
        batch_size: int = 32
    ) -> Tensor:
        """
        Get embeddings for a batch of texts.
        
        Args:
            texts: List of input texts
            pooling: Pooling strategy
            batch_size: Batch size for processing
            
        Returns:
            Text embeddings tensor [num_texts, embedding_dim]
        """
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embs = torch.stack([
                self.get_text_embedding(text, pooling)
                for text in batch
            ])
            embeddings.append(batch_embs)
        
        return torch.cat(embeddings, dim=0)
    
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        """
        Generate text from a prompt (for generative models).
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional generation arguments
            
        Returns:
            Generated text string
            
        Raises:
            NotImplementedError: If model doesn't support generation
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support text generation"
        )
    
    @property
    def is_generative(self) -> bool:
        """Whether this model supports text generation."""
        return False
    
    def ensure_loaded(self):
        """Ensure the model is loaded."""
        if not self._is_loaded:
            self.load_model()
    
    def to(self, device: Union[str, torch.device]) -> 'BaseLLM':
        """Move model to device."""
        self.device = torch.device(device) if isinstance(device, str) else device
        if self.model is not None:
            self.model = self.model.to(self.device)
        return self
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model={self.model_name}, "
            f"embedding_dim={self.embedding_dim if self._is_loaded else 'unknown'}, "
            f"device={self.device})"
        )
