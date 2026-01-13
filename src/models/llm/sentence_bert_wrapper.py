"""
Sentence-BERT Wrapper

Wrapper for Sentence-BERT models using the sentence-transformers library.
"""

from typing import Optional, List

import torch
from torch import Tensor

from .base_llm import BaseLLM


class SentenceBERTWrapper(BaseLLM):
    """
    Wrapper for Sentence-BERT models.
    
    Uses the sentence-transformers library for efficient
    sentence embedding generation.
    """
    
    # Known model configurations
    MODEL_CONFIGS = {
        'sentence-transformers/all-MiniLM-L6-v2': {'dim': 384},
        'sentence-transformers/all-mpnet-base-v2': {'dim': 768},
        'sentence-transformers/paraphrase-MiniLM-L6-v2': {'dim': 384},
        'all-MiniLM-L6-v2': {'dim': 384},
        'all-mpnet-base-v2': {'dim': 768},
    }
    
    def __init__(
        self,
        model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
        device: Optional[str] = None,
        max_length: int = 256,
        **kwargs
    ):
        """
        Initialize Sentence-BERT wrapper.
        
        Args:
            model_name: Model name (sentence-transformers format)
            device: Device to use
            max_length: Maximum sequence length
        """
        super().__init__(model_name, device, max_length)
        self._embedding_dim = self.MODEL_CONFIGS.get(model_name, {}).get('dim', 384)
    
    def load_model(self):
        """Load Sentence-BERT model."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for SentenceBERTWrapper. "
                "Install with: pip install sentence-transformers"
            )
        
        device_str = 'cuda' if self.device.type == 'cuda' else 'cpu'
        self.model = SentenceTransformer(self.model_name, device=device_str)
        self.model.max_seq_length = self.max_length
        self._embedding_dim = self.model.get_sentence_embedding_dimension()
        self._is_loaded = True
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self._embedding_dim
    
    def get_text_embedding(
        self,
        text: str,
        pooling: str = 'mean'  # Sentence-BERT always uses mean pooling
    ) -> Tensor:
        """
        Get embedding for a single text.
        
        Args:
            text: Input text
            pooling: Ignored (Sentence-BERT uses its own pooling)
            
        Returns:
            Text embedding [embedding_dim]
        """
        self.ensure_loaded()
        
        embedding = self.model.encode(
            text,
            convert_to_tensor=True,
            show_progress_bar=False
        )
        
        return embedding
    
    def get_batch_embeddings(
        self,
        texts: List[str],
        pooling: str = 'mean',
        batch_size: int = 32
    ) -> Tensor:
        """
        Get embeddings for a batch of texts (optimized).
        
        Args:
            texts: List of input texts
            pooling: Ignored
            batch_size: Processing batch size
            
        Returns:
            Text embeddings [num_texts, embedding_dim]
        """
        self.ensure_loaded()
        
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=True,
            batch_size=batch_size,
            show_progress_bar=False
        )
        
        return embeddings
    
    def compute_similarity(
        self,
        text1: str,
        text2: str
    ) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity score
        """
        self.ensure_loaded()
        
        emb1 = self.get_text_embedding(text1)
        emb2 = self.get_text_embedding(text2)
        
        similarity = torch.nn.functional.cosine_similarity(
            emb1.unsqueeze(0),
            emb2.unsqueeze(0)
        )
        
        return similarity.item()
    
    def compute_batch_similarity(
        self,
        texts1: List[str],
        texts2: List[str]
    ) -> Tensor:
        """
        Compute pairwise cosine similarities.
        
        Args:
            texts1: First list of texts
            texts2: Second list of texts
            
        Returns:
            Similarity matrix [len(texts1), len(texts2)]
        """
        self.ensure_loaded()
        
        emb1 = self.get_batch_embeddings(texts1)
        emb2 = self.get_batch_embeddings(texts2)
        
        # Normalize
        emb1 = torch.nn.functional.normalize(emb1, p=2, dim=1)
        emb2 = torch.nn.functional.normalize(emb2, p=2, dim=1)
        
        # Compute similarity matrix
        similarity = torch.mm(emb1, emb2.t())
        
        return similarity
