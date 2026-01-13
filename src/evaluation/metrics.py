"""
Standard ML Metrics

Standard classification metrics for evaluation.
"""

from typing import List, Optional, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score as sklearn_accuracy,
    f1_score as sklearn_f1,
    precision_score as sklearn_precision,
    recall_score as sklearn_recall,
    confusion_matrix as sklearn_confusion_matrix
)
import torch


def accuracy(
    y_true: Union[torch.Tensor, np.ndarray, List],
    y_pred: Union[torch.Tensor, np.ndarray, List]
) -> float:
    """
    Compute classification accuracy.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        Accuracy score
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return sklearn_accuracy(y_true, y_pred)


def f1_score(
    y_true: Union[torch.Tensor, np.ndarray, List],
    y_pred: Union[torch.Tensor, np.ndarray, List],
    average: str = 'macro'
) -> float:
    """
    Compute F1 score.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        average: Averaging method ('macro', 'micro', 'weighted')
        
    Returns:
        F1 score
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return sklearn_f1(y_true, y_pred, average=average, zero_division=0)


def precision(
    y_true: Union[torch.Tensor, np.ndarray, List],
    y_pred: Union[torch.Tensor, np.ndarray, List],
    average: str = 'macro'
) -> float:
    """
    Compute precision score.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        average: Averaging method
        
    Returns:
        Precision score
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return sklearn_precision(y_true, y_pred, average=average, zero_division=0)


def recall(
    y_true: Union[torch.Tensor, np.ndarray, List],
    y_pred: Union[torch.Tensor, np.ndarray, List],
    average: str = 'macro'
) -> float:
    """
    Compute recall score.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        average: Averaging method
        
    Returns:
        Recall score
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return sklearn_recall(y_true, y_pred, average=average, zero_division=0)


def confusion_matrix(
    y_true: Union[torch.Tensor, np.ndarray, List],
    y_pred: Union[torch.Tensor, np.ndarray, List]
) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        Confusion matrix
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return sklearn_confusion_matrix(y_true, y_pred)


def _to_numpy(x: Union[torch.Tensor, np.ndarray, List]) -> np.ndarray:
    """Convert input to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    elif isinstance(x, list):
        return np.array(x)
    return x


def compute_all_metrics(
    y_true: Union[torch.Tensor, np.ndarray, List],
    y_pred: Union[torch.Tensor, np.ndarray, List]
) -> dict:
    """
    Compute all standard metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary of metrics
    """
    return {
        'accuracy': accuracy(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_micro': f1_score(y_true, y_pred, average='micro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision_macro': precision(y_true, y_pred, average='macro'),
        'recall_macro': recall(y_true, y_pred, average='macro'),
    }
