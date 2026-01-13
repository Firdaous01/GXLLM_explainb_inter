"""
Explainability Metrics

Metrics specific to evaluating graph explanations.
"""

from typing import List, Dict, Optional, Tuple, Any

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import subgraph
import numpy as np

# Import from relative path
import sys
sys.path.append('..')
from ..models.explainers.base_explainer import Explanation


def compute_fidelity_positive(
    model: nn.Module,
    data: Data,
    explanation: Explanation,
    device: Optional[str] = None
) -> float:
    """
    Compute fidelity+ (faithfulness) of an explanation.
    
    Measures if the model prediction is maintained when using
    only the explanation subgraph.
    
    Args:
        model: GNN model
        data: Graph data
        explanation: Explanation to evaluate
        device: Device for computation
        
    Returns:
        Fidelity+ score (1.0 if prediction preserved, 0.0 otherwise)
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    data = data.to(device)
    target_idx = explanation.target_node
    
    with torch.no_grad():
        # Original prediction
        orig_out = model(data.x, data.edge_index)
        orig_pred = orig_out[target_idx].argmax().item()
        
        # Prediction with only explanation nodes
        if len(explanation.explanation_nodes) == 0:
            return 0.0
        
        expl_nodes = torch.tensor(explanation.explanation_nodes, device=device)
        
        # Create masked features (zero out non-explanation nodes)
        x_masked = data.x.clone()
        mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
        mask[expl_nodes] = True
        x_masked[~mask] = 0
        
        expl_out = model(x_masked, data.edge_index)
        expl_pred = expl_out[target_idx].argmax().item()
        
        return 1.0 if expl_pred == orig_pred else 0.0


def compute_fidelity_negative(
    model: nn.Module,
    data: Data,
    explanation: Explanation,
    device: Optional[str] = None
) -> float:
    """
    Compute fidelity- of an explanation.
    
    Measures if the model prediction changes when removing
    the explanation subgraph.
    
    Args:
        model: GNN model
        data: Graph data
        explanation: Explanation to evaluate
        device: Device for computation
        
    Returns:
        Fidelity- score (1.0 if prediction changes, 0.0 otherwise)
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    data = data.to(device)
    target_idx = explanation.target_node
    
    with torch.no_grad():
        # Original prediction
        orig_out = model(data.x, data.edge_index)
        orig_pred = orig_out[target_idx].argmax().item()
        
        # Remove explanation nodes (except target)
        remove_nodes = [
            n for n in explanation.explanation_nodes 
            if n != target_idx
        ]
        
        if not remove_nodes:
            return 0.0
        
        x_removed = data.x.clone()
        remove_mask = torch.tensor(remove_nodes, device=device)
        x_removed[remove_mask] = 0
        
        removed_out = model(x_removed, data.edge_index)
        removed_pred = removed_out[target_idx].argmax().item()
        
        return 1.0 if removed_pred != orig_pred else 0.0


def compute_sparsity(
    explanation: Explanation,
    model: Optional[nn.Module] = None,
    data: Optional[Data] = None,
    num_hops: int = 2
) -> float:
    """
    Compute sparsity of an explanation.
    
    Sparsity = |explanation nodes| / |computation graph nodes|
    Lower is better (sparser explanations).
    
    Args:
        explanation: Explanation to evaluate
        model: GNN model (for computing computation graph)
        data: Graph data
        num_hops: Number of hops for computation graph
        
    Returns:
        Sparsity score [0, 1]
    """
    if explanation.computation_graph_size is not None:
        comp_size = explanation.computation_graph_size
    elif model is not None and data is not None:
        from torch_geometric.utils import k_hop_subgraph
        subset, _, _, _ = k_hop_subgraph(
            node_idx=explanation.target_node,
            num_hops=num_hops,
            edge_index=data.edge_index,
            relabel_nodes=False
        )
        comp_size = len(subset)
    else:
        # Fallback: use total nodes as estimate
        comp_size = max(explanation.explanation_nodes) + 1 if explanation.explanation_nodes else 1
    
    if comp_size == 0:
        return 0.0
    
    return len(explanation.explanation_nodes) / comp_size


def compute_explanation_accuracy(
    model: nn.Module,
    data: Data,
    explanation: Explanation,
    device: Optional[str] = None
) -> float:
    """
    Compute classification accuracy on explanation subgraph.
    
    Args:
        model: GNN model
        data: Graph data
        explanation: Explanation to evaluate
        device: Device for computation
        
    Returns:
        Accuracy on explanation nodes
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    data = data.to(device)
    
    if len(explanation.explanation_nodes) == 0:
        return 0.0
    
    expl_nodes = torch.tensor(explanation.explanation_nodes, device=device)
    
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        preds = out[expl_nodes].argmax(dim=1)
        labels = data.y[expl_nodes]
        
        correct = (preds == labels).sum().item()
        total = len(expl_nodes)
        
        return correct / total if total > 0 else 0.0


def evaluate_all_metrics(
    model: nn.Module,
    data: Data,
    explanations: List[Explanation],
    device: Optional[str] = None,
    num_hops: int = 2
) -> Dict[str, Any]:
    """
    Compute all explainability metrics for a set of explanations.
    
    Args:
        model: GNN model
        data: Graph data
        explanations: List of explanations to evaluate
        device: Device for computation
        num_hops: Number of hops for computation graphs
        
    Returns:
        Dictionary with aggregated metrics
    """
    if not explanations:
        return {}
    
    fidelity_pos = []
    fidelity_neg = []
    sparsities = []
    expl_accuracies = []
    
    for expl in explanations:
        fidelity_pos.append(
            compute_fidelity_positive(model, data, expl, device)
        )
        fidelity_neg.append(
            compute_fidelity_negative(model, data, expl, device)
        )
        sparsities.append(
            compute_sparsity(expl, model, data, num_hops)
        )
        expl_accuracies.append(
            compute_explanation_accuracy(model, data, expl, device)
        )
    
    return {
        'fidelity_positive': {
            'mean': np.mean(fidelity_pos),
            'std': np.std(fidelity_pos),
            'values': fidelity_pos
        },
        'fidelity_negative': {
            'mean': np.mean(fidelity_neg),
            'std': np.std(fidelity_neg),
            'values': fidelity_neg
        },
        'sparsity': {
            'mean': np.mean(sparsities),
            'std': np.std(sparsities),
            'values': sparsities
        },
        'explanation_accuracy': {
            'mean': np.mean(expl_accuracies),
            'std': np.std(expl_accuracies),
            'values': expl_accuracies
        },
        'num_explanations': len(explanations)
    }


def compute_faithfulness_curve(
    model: nn.Module,
    data: Data,
    explanation: Explanation,
    steps: int = 10,
    device: Optional[str] = None
) -> Tuple[List[float], List[float]]:
    """
    Compute faithfulness curve by progressively removing nodes.
    
    Args:
        model: GNN model
        data: Graph data
        explanation: Explanation with node importance
        steps: Number of removal steps
        device: Device for computation
        
    Returns:
        Tuple of (removal_fractions, prediction_changes)
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    data = data.to(device)
    target_idx = explanation.target_node
    
    # Sort nodes by importance
    if explanation.node_importance:
        sorted_nodes = sorted(
            [(n, imp) for n, imp in explanation.node_importance.items() if n != target_idx],
            key=lambda x: x[1],
            reverse=True
        )
        sorted_nodes = [n for n, _ in sorted_nodes]
    else:
        sorted_nodes = [n for n in explanation.explanation_nodes if n != target_idx]
    
    if not sorted_nodes:
        return [], []
    
    removal_fractions = []
    prediction_probs = []
    
    with torch.no_grad():
        # Original prediction probability
        orig_out = model(data.x, data.edge_index)
        orig_pred = orig_out[target_idx].argmax().item()
        orig_prob = torch.softmax(orig_out[target_idx], dim=0)[orig_pred].item()
        
        removal_fractions.append(0.0)
        prediction_probs.append(orig_prob)
        
        # Progressive removal
        x_current = data.x.clone()
        step_size = max(1, len(sorted_nodes) // steps)
        
        for i in range(0, len(sorted_nodes), step_size):
            nodes_to_remove = sorted_nodes[i:i + step_size]
            remove_mask = torch.tensor(nodes_to_remove, device=device)
            x_current[remove_mask] = 0
            
            out = model(x_current, data.edge_index)
            prob = torch.softmax(out[target_idx], dim=0)[orig_pred].item()
            
            fraction = (i + step_size) / len(sorted_nodes)
            removal_fractions.append(min(1.0, fraction))
            prediction_probs.append(prob)
    
    return removal_fractions, prediction_probs
