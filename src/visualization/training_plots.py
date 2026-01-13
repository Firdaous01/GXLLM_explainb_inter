"""
Training Visualization

Plots for training curves and model diagnostics.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str = "Training Curves",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 4)
) -> plt.Figure:
    """
    Plot training curves for GNN/projector training.
    
    Args:
        history: Dictionary with 'train_loss', 'train_acc', 'val_acc', etc.
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    epochs = range(1, len(history.get('train_loss', [])) + 1)
    
    # Loss curve
    if 'train_loss' in history:
        axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='blue')
    if 'val_loss' in history:
        axes[0].plot(epochs, history['val_loss'], label='Val Loss', color='orange')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curve
    if 'train_acc' in history:
        axes[1].plot(epochs, history['train_acc'], label='Train Acc', color='blue')
    if 'val_acc' in history:
        axes[1].plot(epochs, history['val_acc'], label='Val Acc', color='orange')
    if 'test_acc' in history:
        axes[1].plot(epochs, history['test_acc'], label='Test Acc', color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Best epoch marker
    best_epoch = history.get('best_epoch', 0)
    best_val = history.get('best_val_acc', 0)
    
    # Final metrics
    final_metrics = f"Best Val Acc: {best_val:.4f} (Epoch {best_epoch + 1})\n"
    if 'final_test_acc' in history:
        final_metrics += f"Final Test Acc: {history['final_test_acc']:.4f}\n"
    if 'final_test_f1' in history:
        final_metrics += f"Final Test F1: {history['final_test_f1']:.4f}"
    
    axes[2].text(0.5, 0.5, final_metrics, ha='center', va='center',
                 fontsize=12, transform=axes[2].transAxes,
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    axes[2].axis('off')
    axes[2].set_title('Final Metrics')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_projector_loss(
    history: Dict[str, List[float]],
    title: str = "Projector Training",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 4)
) -> plt.Figure:
    """
    Plot projector training curves.
    
    Args:
        history: Dictionary with 'loss', 'alignment_loss', 'contrastive_loss'
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    epochs = range(1, len(history.get('loss', [])) + 1)
    
    # Combined loss
    if 'loss' in history:
        axes[0].plot(epochs, history['loss'], label='Total Loss', color='blue')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Component losses
    if 'alignment_loss' in history:
        axes[1].plot(epochs, history['alignment_loss'], 
                    label='Alignment', color='green')
    if 'contrastive_loss' in history:
        axes[1].plot(epochs, history['contrastive_loss'], 
                    label='Contrastive', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Component Losses')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_learning_rate(
    lr_history: List[float],
    title: str = "Learning Rate Schedule",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot learning rate schedule.
    
    Args:
        lr_history: List of learning rates per epoch
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    
    epochs = range(1, len(lr_history) + 1)
    ax.plot(epochs, lr_history, color='blue')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
