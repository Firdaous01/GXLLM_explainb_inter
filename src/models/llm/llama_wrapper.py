"""
LLaMA Wrapper

Wrapper for LLaMA-2 models with optional 8-bit quantization.
"""

from typing import Optional, List

import torch
from torch import Tensor

from .base_llm import BaseLLM


class LLaMAWrapper(BaseLLM):
    """
    Wrapper for LLaMA-2 models.
    
    Supports text generation and embedding extraction.
    Optional 8-bit quantization for memory efficiency.
    """
    
    def __init__(
        self,
        model_name: str = 'meta-llama/Llama-2-7b-hf',
        device: Optional[str] = None,
        max_length: int = 4096,
        quantize_8bit: bool = True,
        use_auth_token: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize LLaMA wrapper.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use
            max_length: Maximum sequence length
            quantize_8bit: Whether to use 8-bit quantization
            use_auth_token: HuggingFace auth token (required for LLaMA)
        """
        super().__init__(model_name, device, max_length)
        self.quantize_8bit = quantize_8bit
        self.use_auth_token = use_auth_token
        self._embedding_dim = 4096  # LLaMA-7B hidden size
    
    def load_model(self):
        """Load LLaMA model with optional quantization."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError("transformers is required for LLaMAWrapper")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            token=self.use_auth_token
        )
        
        # Set padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with optional quantization
        if self.quantize_8bit:
            try:
                from transformers import BitsAndBytesConfig
                
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_threshold=6.0
                )
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=quantization_config,
                    device_map='auto',
                    token=self.use_auth_token
                )
            except ImportError:
                print("bitsandbytes not available, loading without quantization")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                    device_map='auto',
                    token=self.use_auth_token
                )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map='auto',
                token=self.use_auth_token
            )
        
        self.model.eval()
        self._is_loaded = True
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self._embedding_dim
    
    @property
    def is_generative(self) -> bool:
        """LLaMA supports text generation."""
        return True
    
    def get_text_embedding(
        self,
        text: str,
        pooling: str = 'last'
    ) -> Tensor:
        """
        Get embedding for a single text.
        
        Args:
            text: Input text
            pooling: Pooling strategy ('last', 'mean')
            
        Returns:
            Text embedding [embedding_dim]
        """
        self.ensure_loaded()
        
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=self.max_length,
            truncation=True,
            padding=True
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True
            )
        
        hidden_states = outputs.hidden_states[-1]
        
        if pooling == 'last':
            # Use the last token's embedding
            seq_lengths = inputs['attention_mask'].sum(dim=1) - 1
            embedding = hidden_states[0, seq_lengths[0].item(), :]
        elif pooling == 'mean':
            mask = inputs['attention_mask'].unsqueeze(-1).float()
            sum_hidden = (hidden_states * mask).sum(dim=1)
            embedding = sum_hidden / mask.sum(dim=1)
            embedding = embedding.squeeze(0)
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")
        
        return embedding.float()
    
    def get_batch_embeddings(
        self,
        texts: List[str],
        pooling: str = 'last',
        batch_size: int = 4
    ) -> Tensor:
        """
        Get embeddings for a batch of texts.
        
        Note: Uses smaller batch size due to LLaMA's memory requirements.
        """
        self.ensure_loaded()
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                max_length=self.max_length,
                truncation=True,
                padding=True
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(
                    **inputs,
                    output_hidden_states=True
                )
            
            hidden_states = outputs.hidden_states[-1]
            
            if pooling == 'last':
                seq_lengths = inputs['attention_mask'].sum(dim=1) - 1
                embeddings = torch.stack([
                    hidden_states[i, seq_lengths[i].item(), :]
                    for i in range(len(batch_texts))
                ])
            else:  # mean
                mask = inputs['attention_mask'].unsqueeze(-1).float()
                sum_hidden = (hidden_states * mask).sum(dim=1)
                embeddings = sum_hidden / mask.sum(dim=1)
            
            all_embeddings.append(embeddings.float().cpu())
        
        return torch.cat(all_embeddings, dim=0)
    
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        **kwargs
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            top_k: Top-k sampling
            do_sample: Whether to use sampling
            
        Returns:
            Generated text string
        """
        self.ensure_loaded()
        
        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=self.max_length - max_new_tokens
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs
            )
        
        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )
        
        # Remove the prompt from the output
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()
        
        return generated_text
    
    def generate_explanation(
        self,
        node_description: str,
        neighbor_descriptions: List[str],
        prediction: str,
        max_new_tokens: int = 150
    ) -> str:
        """
        Generate an explanation for a node prediction.
        
        Args:
            node_description: Description of the target node
            neighbor_descriptions: Descriptions of neighbor nodes
            prediction: The model's prediction
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Generated explanation text
        """
        neighbors_text = "\n".join([
            f"- {desc}" for desc in neighbor_descriptions[:5]
        ])
        
        prompt = f"""Given the following information about a node in a graph:

Target Node: {node_description}

Connected Nodes:
{neighbors_text}

The model predicted this node belongs to the class: {prediction}

Explain why this prediction makes sense based on the graph structure and node attributes. Focus on which connected nodes support this prediction and why:

Explanation:"""
        
        return self.generate_text(prompt, max_new_tokens=max_new_tokens)
