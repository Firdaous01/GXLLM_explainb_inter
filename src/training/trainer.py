"""
Unified Trainer

Unified trainer class supporting both GNN and projector training.
"""

from typing import Dict, Optional, Any, Tuple
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from .train_gnn import train_gnn, GNNTrainer
from .train_projector import train_projector, ProjectorTrainer


class Trainer:
    """
    Unified Trainer class for GXLLM experiments.
    
    Supports GNN training, projector training, and full pipeline training
    with experiment tracking and reproducibility.
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        experiment_name: str = "gxllm_experiment",
        checkpoint_dir: str = "./experiments/checkpoints",
        use_wandb: bool = False,
        wandb_project: str = "gxllm-explainability"
    ):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
            experiment_name: Name for this experiment
            checkpoint_dir: Directory to save checkpoints
            use_wandb: Whether to use wandb logging
            wandb_project: Wandb project name
        """
        self.config = config or {}
        self.experiment_name = experiment_name
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.wandb_run = None
        
        self.device = torch.device(
            self.config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        )
        
        self.history = {
            'gnn': None,
            'projector': None
        }
    
    def set_seed(self, seed: int):
        """
        Set random seeds for reproducibility.
        
        Args:
            seed: Random seed
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    def init_wandb(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize wandb run.
        
        Args:
            config: Configuration to log
        """
        if not self.use_wandb:
            return
        
        try:
            import wandb
            
            self.wandb_run = wandb.init(
                project=self.wandb_project,
                name=self.experiment_name,
                config=config or self.config,
                reinit=True
            )
        except ImportError:
            print("wandb not installed, skipping logging")
            self.use_wandb = False
    
    def finish_wandb(self):
        """Finish wandb run."""
        if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None
    
    def train_gnn(
        self,
        model: nn.Module,
        data: Data,
        gnn_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Train a GNN model.
        
        Args:
            model: GNN model
            data: Graph data
            gnn_config: GNN training configuration
            
        Returns:
            Training history
        """
        config = self.config.get('training', {}).get('gnn', {})
        if gnn_config:
            config.update(gnn_config)
        
        checkpoint_path = self.checkpoint_dir / f"{self.experiment_name}_gnn.pt"
        
        history = train_gnn(
            model=model,
            data=data,
            epochs=config.get('epochs', 200),
            lr=config.get('learning_rate', 0.01),
            weight_decay=config.get('weight_decay', 0.0005),
            patience=config.get('patience', 20),
            device=str(self.device),
            verbose=True,
            checkpoint_path=str(checkpoint_path)
        )
        
        self.history['gnn'] = history
        
        # Log to wandb
        if self.wandb_run is not None:
            self.wandb_run.log({
                'gnn/final_test_accuracy': history['final_test_acc'],
                'gnn/final_test_f1': history['final_test_f1'],
                'gnn/best_val_accuracy': history['best_val_acc']
            })
        
        return history
    
    def train_projector(
        self,
        projector: nn.Module,
        gnn_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        projector_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Train a projector module.
        
        Args:
            projector: Projector module
            gnn_embeddings: GNN embeddings
            text_embeddings: Text embeddings
            labels: Optional labels
            projector_config: Projector training configuration
            
        Returns:
            Training history
        """
        config = self.config.get('training', {}).get('projector', {})
        if projector_config:
            config.update(projector_config)
        
        checkpoint_path = self.checkpoint_dir / f"{self.experiment_name}_projector.pt"
        
        history = train_projector(
            projector=projector,
            gnn_embeddings=gnn_embeddings,
            text_embeddings=text_embeddings,
            labels=labels,
            epochs=config.get('epochs', 100),
            batch_size=config.get('batch_size', 64),
            lr=config.get('learning_rate', 0.001),
            weight_decay=config.get('weight_decay', 0.0001),
            beta=config.get('loss', {}).get('beta', 0.5),
            warmup_epochs=config.get('scheduler', {}).get('warmup_epochs', 5),
            device=str(self.device),
            verbose=True,
            checkpoint_path=str(checkpoint_path)
        )
        
        self.history['projector'] = history
        
        # Log to wandb
        if self.wandb_run is not None:
            self.wandb_run.log({
                'projector/best_loss': history['best_loss']
            })
        
        return history
    
    def train_full_pipeline(
        self,
        gnn_model: nn.Module,
        projector: nn.Module,
        data: Data,
        llm_wrapper,
        text_generator,
        seed: int = 42
    ) -> Dict[str, Any]:
        """
        Train the full GXLLM pipeline.
        
        Args:
            gnn_model: GNN model
            projector: Projector module
            data: Graph data
            llm_wrapper: LLM wrapper
            text_generator: Text generator
            seed: Random seed
            
        Returns:
            Combined training history
        """
        self.set_seed(seed)
        self.init_wandb({'seed': seed})
        
        # Train GNN
        print("=" * 50)
        print("Training GNN...")
        print("=" * 50)
        gnn_history = self.train_gnn(gnn_model, data)
        
        # Prepare embeddings for projector
        print("\n" + "=" * 50)
        print("Preparing embeddings...")
        print("=" * 50)
        
        gnn_model.eval()
        data = data.to(self.device)
        
        with torch.no_grad():
            gnn_embeddings = gnn_model.get_embeddings(data.x, data.edge_index)
        
        # Generate text embeddings
        texts = text_generator.get_all_texts()
        llm_wrapper.ensure_loaded()
        text_embeddings = llm_wrapper.get_batch_embeddings(texts)
        
        # Train projector
        print("\n" + "=" * 50)
        print("Training Projector...")
        print("=" * 50)
        projector_history = self.train_projector(
            projector=projector,
            gnn_embeddings=gnn_embeddings.cpu(),
            text_embeddings=text_embeddings.cpu(),
            labels=data.y.cpu()
        )
        
        self.finish_wandb()
        
        return {
            'gnn': gnn_history,
            'projector': projector_history
        }
    
    def load_checkpoint(
        self,
        model: nn.Module,
        checkpoint_name: str
    ) -> nn.Module:
        """
        Load a model checkpoint.
        
        Args:
            model: Model to load weights into
            checkpoint_name: Name of checkpoint file
            
        Returns:
            Model with loaded weights
        """
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        if checkpoint_path.exists():
            model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
            print(f"Loaded checkpoint from {checkpoint_path}")
        else:
            print(f"Checkpoint not found: {checkpoint_path}")
        return model
    
    def save_checkpoint(
        self,
        model: nn.Module,
        checkpoint_name: str
    ):
        """
        Save a model checkpoint.
        
        Args:
            model: Model to save
            checkpoint_name: Name for checkpoint file
        """
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")
