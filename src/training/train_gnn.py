"""
GNN Training Module

Training script for GNN models with early stopping and checkpointing.
"""

from typing import Dict, Optional, Tuple, Any
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch_geometric.data import Data
from sklearn.metrics import accuracy_score, f1_score

from ..models.gnn.base_gnn import BaseGNN


def train_gnn(
    model: BaseGNN,
    data: Data,
    epochs: int = 200,
    lr: float = 0.01,
    weight_decay: float = 0.0005,
    patience: int = 20,
    min_delta: float = 0.001,
    device: Optional[str] = None,
    verbose: bool = True,
    checkpoint_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Train a GNN model for node classification.
    
    Args:
        model: GNN model to train
        data: Graph data with train/val/test masks
        epochs: Maximum training epochs
        lr: Learning rate
        weight_decay: L2 regularization weight
        patience: Early stopping patience
        min_delta: Minimum improvement for early stopping
        device: Device to train on
        verbose: Whether to print progress
        checkpoint_path: Path to save best model
        
    Returns:
        Dictionary with training history and metrics
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)
    
    model = model.to(device)
    data = data.to(device)
    
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'test_acc': [],
        'best_epoch': 0
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    best_state = None
    
    for epoch in range(epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        
        out = model(data.x, data.edge_index)
        train_loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        train_loss.backward()
        optimizer.step()
        
        # Evaluation
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            
            # Training metrics
            train_pred = out[data.train_mask].argmax(dim=1)
            train_acc = accuracy_score(
                data.y[data.train_mask].cpu(), 
                train_pred.cpu()
            )
            
            # Validation metrics
            val_loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask])
            val_pred = out[data.val_mask].argmax(dim=1)
            val_acc = accuracy_score(
                data.y[data.val_mask].cpu(), 
                val_pred.cpu()
            )
            
            # Test metrics
            test_pred = out[data.test_mask].argmax(dim=1)
            test_acc = accuracy_score(
                data.y[data.test_mask].cpu(), 
                test_pred.cpu()
            )
        
        # Update scheduler
        scheduler.step(val_acc)
        
        # Record history
        history['train_loss'].append(train_loss.item())
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss.item())
        history['val_acc'].append(val_acc)
        history['test_acc'].append(test_acc)
        
        # Check for improvement
        if val_acc > best_val_acc + min_delta:
            best_val_acc = val_acc
            patience_counter = 0
            best_state = model.state_dict().copy()
            history['best_epoch'] = epoch
            
            if checkpoint_path:
                torch.save(best_state, checkpoint_path)
        else:
            patience_counter += 1
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:3d}: "
                  f"Train Loss: {train_loss.item():.4f}, "
                  f"Train Acc: {train_acc:.4f}, "
                  f"Val Acc: {val_acc:.4f}")
        
        # Early stopping
        if patience_counter >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch + 1}")
            break
    
    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        
        test_pred = out[data.test_mask].argmax(dim=1)
        test_labels = data.y[data.test_mask].cpu()
        test_pred_cpu = test_pred.cpu()
        
        final_test_acc = accuracy_score(test_labels, test_pred_cpu)
        final_test_f1 = f1_score(test_labels, test_pred_cpu, average='macro')
    
    history['final_test_acc'] = final_test_acc
    history['final_test_f1'] = final_test_f1
    history['best_val_acc'] = best_val_acc
    
    if verbose:
        print(f"\nBest Val Acc: {best_val_acc:.4f} (Epoch {history['best_epoch'] + 1})")
        print(f"Final Test Acc: {final_test_acc:.4f}")
        print(f"Final Test F1: {final_test_f1:.4f}")
    
    return history


class GNNTrainer:
    """
    GNN Trainer class with additional features.
    
    Supports wandb logging, reproducibility, and experiment tracking.
    """
    
    def __init__(
        self,
        model: BaseGNN,
        data: Data,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: GNN model
            data: Graph data
            config: Training configuration
        """
        self.model = model
        self.data = data
        self.config = config or {}
        
        # Default config
        self.epochs = self.config.get('epochs', 200)
        self.lr = self.config.get('learning_rate', 0.01)
        self.weight_decay = self.config.get('weight_decay', 0.0005)
        self.patience = self.config.get('patience', 20)
        
        self.device = torch.device(
            self.config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        )
        
        self.history = None
    
    def train(
        self,
        wandb_run = None,
        checkpoint_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            wandb_run: Optional wandb run for logging
            checkpoint_path: Path to save checkpoints
            
        Returns:
            Training history
        """
        self.history = train_gnn(
            model=self.model,
            data=self.data,
            epochs=self.epochs,
            lr=self.lr,
            weight_decay=self.weight_decay,
            patience=self.patience,
            device=str(self.device),
            checkpoint_path=checkpoint_path
        )
        
        # Log to wandb if provided
        if wandb_run is not None:
            for epoch, (train_loss, train_acc, val_acc, test_acc) in enumerate(zip(
                self.history['train_loss'],
                self.history['train_acc'],
                self.history['val_acc'],
                self.history['test_acc']
            )):
                wandb_run.log({
                    'train/loss': train_loss,
                    'train/accuracy': train_acc,
                    'val/accuracy': val_acc,
                    'test/accuracy': test_acc,
                    'epoch': epoch
                })
            
            wandb_run.log({
                'final/test_accuracy': self.history['final_test_acc'],
                'final/test_f1': self.history['final_test_f1'],
                'final/best_val_accuracy': self.history['best_val_acc']
            })
        
        return self.history
    
    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate the trained model.
        
        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        self.model.to(self.device)
        data = self.data.to(self.device)
        
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            
            test_pred = out[data.test_mask].argmax(dim=1).cpu()
            test_labels = data.y[data.test_mask].cpu()
            
            return {
                'accuracy': accuracy_score(test_labels, test_pred),
                'f1_macro': f1_score(test_labels, test_pred, average='macro'),
                'f1_micro': f1_score(test_labels, test_pred, average='micro'),
            }
