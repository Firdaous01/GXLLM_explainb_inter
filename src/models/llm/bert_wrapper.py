"""
BERT Wrapper

Wrapper for BERT models including BERT-base, BERT-large, and DistilBERT.
"""

from typing import Optional, List

import torch
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from .base_llm import BaseLLM


class BERTWrapper(BaseLLM):
    """
    Wrapper for BERT-family models.
    
    Supports:
    - bert-base-uncased
    - bert-large-uncased
    - distilbert-base-uncased
    """
    
    # Known model configurations
    MODEL_CONFIGS = {
        'bert-base-uncased': {'dim': 768},
        'bert-large-uncased': {'dim': 1024},
        'distilbert-base-uncased': {'dim': 768},
    }
    
    def __init__(
        self,
        model_name: str = 'bert-base-uncased',
        device: Optional[str] = None,
        max_length: int = 512,
        pooling: str = 'cls',
        **kwargs
    ):
        """
        Initialize BERT wrapper.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use
            max_length: Maximum sequence length
            pooling: Default pooling strategy ('cls', 'mean', 'max')
        """
        super().__init__(model_name, device, max_length)
        self.default_pooling = pooling
        self._embedding_dim = self.MODEL_CONFIGS.get(model_name, {}).get('dim', 768)
    
    def load_model(self):
        """Load BERT model and tokenizer."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
        self._is_loaded = True
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self._embedding_dim
    
    def _pool_embeddings(
        self,
        outputs,
        attention_mask: Tensor,
        pooling: str
    ) -> Tensor:
        """
        Pool token embeddings into a single vector.
        
        Args:
            outputs: Model outputs
            attention_mask: Attention mask
            pooling: Pooling strategy
            
        Returns:
            Pooled embeddings
        """
        hidden_states = outputs.last_hidden_state
        
        if pooling == 'cls':
            return hidden_states[:, 0, :]
        elif pooling == 'mean':
            # Mean pooling with attention mask
            mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask
        elif pooling == 'max':
            # Max pooling with attention mask
            mask = attention_mask.unsqueeze(-1).expand(hidden_states.size())
            hidden_states[~mask.bool()] = float('-inf')
            return torch.max(hidden_states, dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")
    
    def get_text_embedding(
        self,
        text: str,
        pooling: Optional[str] = None
    ) -> Tensor:
        """
        Get embedding for a single text.
        
        Args:
            text: Input text
            pooling: Pooling strategy (uses default if None)
            
        Returns:
            Text embedding [embedding_dim]
        """
        self.ensure_loaded()
        pooling = pooling or self.default_pooling
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=self.max_length,
            truncation=True,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        embedding = self._pool_embeddings(
            outputs, 
            inputs['attention_mask'],
            pooling
        )
        
        return embedding.squeeze(0)
    
    def get_batch_embeddings(
        self,
        texts: List[str],
        pooling: Optional[str] = None,
        batch_size: int = 32
    ) -> Tensor:
        """
        Get embeddings for a batch of texts.
        
        Args:
            texts: List of input texts
            pooling: Pooling strategy
            batch_size: Processing batch size
            
        Returns:
            Text embeddings [num_texts, embedding_dim]
        """
        self.ensure_loaded()
        pooling = pooling or self.default_pooling
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                max_length=self.max_length,
                truncation=True,
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            embeddings = self._pool_embeddings(
                outputs,
                inputs['attention_mask'],
                pooling
            )
            
            all_embeddings.append(embeddings.cpu())
        
        return torch.cat(all_embeddings, dim=0)
    
    def get_token_embeddings(
        self,
        text: str
    ) -> Tensor:
        """
        Get per-token embeddings.
        
        Args:
            text: Input text
            
        Returns:
            Token embeddings [seq_len, embedding_dim]
        """
        self.ensure_loaded()
        
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=self.max_length,
            truncation=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        return outputs.last_hidden_state.squeeze(0)
