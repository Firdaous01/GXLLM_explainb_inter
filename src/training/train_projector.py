"""
Projector Training Module

Training script for embedding projector models.
"""

from typing import Dict, Optional, List, Any, Tuple
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .loss_functions import combined_projector_loss, ProjectorLoss


def train_projector(
    projector: nn.Module,
    gnn_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 0.001,
    weight_decay: float = 0.0001,
    beta: float = 0.5,
    warmup_epochs: int = 5,
    device: Optional[str] = None,
    verbose: bool = True,
    checkpoint_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Train the embedding projector.
    
    Args:
        projector: Projector module to train
        gnn_embeddings: GNN embeddings [num_nodes, gnn_dim]
        text_embeddings: Target text embeddings [num_nodes, llm_dim]
        labels: Optional node labels for supervised contrastive
        epochs: Training epochs
        batch_size: Batch size
        lr: Learning rate
        weight_decay: Weight decay
        beta: Weight for contrastive loss (1-beta for alignment)
        warmup_epochs: Number of warmup epochs
        device: Training device
        verbose: Whether to print progress
        checkpoint_path: Path to save best model
        
    Returns:
        Training history dictionary
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)
    
    projector = projector.to(device)
    gnn_embeddings = gnn_embeddings.to(device)
    text_embeddings = text_embeddings.to(device)
    if labels is not None:
        labels = labels.to(device)
    
    # Create data loader
    if labels is not None:
        dataset = TensorDataset(gnn_embeddings, text_embeddings, labels)
    else:
        dataset = TensorDataset(gnn_embeddings, text_embeddings)
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Optimizer and scheduler
    optimizer = AdamW(projector.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Warmup + Cosine schedule
    warmup_scheduler = LinearLR(
        optimizer, 
        start_factor=0.1, 
        total_iters=warmup_epochs
    )
    main_scheduler = CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=epochs - warmup_epochs, 
        eta_min=lr * 0.01
    )
    
    # Loss function
    loss_fn = ProjectorLoss(beta=beta)
    
    history = {
        'loss': [],
        'alignment_loss': [],
        'contrastive_loss': [],
        'best_epoch': 0
    }
    
    best_loss = float('inf')
    best_state = None
    
    for epoch in range(epochs):
        projector.train()
        epoch_losses = {'total': 0, 'alignment': 0, 'contrastive': 0}
        num_batches = 0
        
        for batch in dataloader:
            if labels is not None:
                gnn_batch, text_batch, label_batch = batch
            else:
                gnn_batch, text_batch = batch
                label_batch = None
            
            optimizer.zero_grad()
            
            # Forward pass
            projected = projector(gnn_batch)
            
            # Compute loss
            loss, loss_dict = loss_fn(
                projected_embeddings=projected,
                text_embeddings=text_batch,
                gnn_embeddings=gnn_batch,
                labels=label_batch
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(projector.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_losses['total'] += loss_dict['total']
            epoch_losses['alignment'] += loss_dict['alignment']
            epoch_losses['contrastive'] += loss_dict['contrastive']
            num_batches += 1
        
        # Update scheduler
        if epoch < warmup_epochs:
            warmup_scheduler.step()
        else:
            main_scheduler.step()
        
        # Compute epoch averages
        avg_loss = epoch_losses['total'] / num_batches
        avg_align = epoch_losses['alignment'] / num_batches
        avg_contrast = epoch_losses['contrastive'] / num_batches
        
        history['loss'].append(avg_loss)
        history['alignment_loss'].append(avg_align)
        history['contrastive_loss'].append(avg_contrast)
        
        # Check for improvement
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = projector.state_dict().copy()
            history['best_epoch'] = epoch
            
            if checkpoint_path:
                torch.save(best_state, checkpoint_path)
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:3d}: "
                  f"Loss: {avg_loss:.4f}, "
                  f"Align: {avg_align:.4f}, "
                  f"Contrast: {avg_contrast:.4f}")
    
    # Load best model
    if best_state is not None:
        projector.load_state_dict(best_state)
    
    history['best_loss'] = best_loss
    
    if verbose:
        print(f"\nBest Loss: {best_loss:.4f} (Epoch {history['best_epoch'] + 1})")
    
    return history


class ProjectorTrainer:
    """
    Projector Trainer class with additional features.
    """
    
    def __init__(
        self,
        projector: nn.Module,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize trainer.
        
        Args:
            projector: Projector module
            config: Training configuration
        """
        self.projector = projector
        self.config = config or {}
        
        # Default config
        self.epochs = self.config.get('epochs', 100)
        self.batch_size = self.config.get('batch_size', 64)
        self.lr = self.config.get('learning_rate', 0.001)
        self.weight_decay = self.config.get('weight_decay', 0.0001)
        self.beta = self.config.get('beta', 0.5)
        self.warmup_epochs = self.config.get('warmup_epochs', 5)
        
        self.device = torch.device(
            self.config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        )
        
        self.history = None
    
    def prepare_embeddings(
        self,
        gnn_model: nn.Module,
        llm_wrapper,
        data,
        text_generator
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare GNN and text embeddings for training.
        
        Args:
            gnn_model: Trained GNN model
            llm_wrapper: LLM wrapper for text embeddings
            data: Graph data
            text_generator: Text generator for node descriptions
            
        Returns:
            Tuple of (gnn_embeddings, text_embeddings, labels)
        """
        gnn_model.eval()
        device = next(gnn_model.parameters()).device
        data = data.to(device)
        
        # Get GNN embeddings
        with torch.no_grad():
            gnn_embeddings = gnn_model.get_embeddings(data.x, data.edge_index)
        
        # Generate text descriptions
        texts = text_generator.get_all_texts()
        
        # Get text embeddings
        llm_wrapper.ensure_loaded()
        text_embeddings = llm_wrapper.get_batch_embeddings(texts)
        
        return gnn_embeddings.cpu(), text_embeddings.cpu(), data.y.cpu()
    
    def train(
        self,
        gnn_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        wandb_run = None,
        checkpoint_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Train the projector.
        
        Args:
            gnn_embeddings: GNN embeddings
            text_embeddings: Text embeddings
            labels: Optional labels
            wandb_run: Optional wandb run
            checkpoint_path: Checkpoint path
            
        Returns:
            Training history
        """
        self.history = train_projector(
            projector=self.projector,
            gnn_embeddings=gnn_embeddings,
            text_embeddings=text_embeddings,
            labels=labels,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            beta=self.beta,
            warmup_epochs=self.warmup_epochs,
            device=str(self.device),
            checkpoint_path=checkpoint_path
        )
        
        # Log to wandb if provided
        if wandb_run is not None:
            for epoch, (loss, align, contrast) in enumerate(zip(
                self.history['loss'],
                self.history['alignment_loss'],
                self.history['contrastive_loss']
            )):
                wandb_run.log({
                    'projector/loss': loss,
                    'projector/alignment_loss': align,
                    'projector/contrastive_loss': contrast,
                    'projector/epoch': epoch
                })
            
            wandb_run.log({
                'projector/best_loss': self.history['best_loss']
            })
        
        return self.history
