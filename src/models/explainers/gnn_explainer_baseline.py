"""
GNNExplainer Baseline

Wrapper for PyTorch Geometric's GNNExplainer.
"""

from typing import Optional, Tuple, List

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer as PYGGNNExplainer

from .base_explainer import BaseExplainer, Explanation


class GNNExplainerBaseline(BaseExplainer):
    """
    GNNExplainer baseline wrapper.
    
    Wraps PyG's GNNExplainer for benchmark comparison.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        data: Data,
        num_hops: int = 2,
        top_k_nodes: int = 10,
        epochs: int = 200,
        lr: float = 0.01,
        **kwargs
    ):
        """
        Initialize GNNExplainer baseline.
        
        Args:
            model: GNN model to explain
            data: Graph data
            num_hops: Number of hops (used for computation graph reference)
            top_k_nodes: Maximum nodes in explanation
            epochs: Training epochs for explainer
            lr: Learning rate
        """
        super().__init__(model, data, num_hops, top_k_nodes)
        
        self.epochs = epochs
        self.lr = lr
        
        # Initialize PyG Explainer
        self.explainer = Explainer(
            model=model,
            algorithm=PYGGNNExplainer(epochs=epochs, lr=lr),
            explanation_type='model',
            node_mask_type='object',
            edge_mask_type='object',
            model_config=dict(
                mode='multiclass_classification',
                task_level='node',
                return_type='log_probs'
            )
        )
    
    def explain_node(
        self,
        node_idx: int,
        **kwargs
    ) -> Explanation:
        """
        Generate explanation using GNNExplainer.
        
        Args:
            node_idx: Target node index
            **kwargs: Additional arguments
            
        Returns:
            Explanation object
        """
        # Get model prediction
        pred, conf = self.get_node_prediction(node_idx)
        
        # Run GNNExplainer
        try:
            pyg_explanation = self.explainer(
                self.data.x,
                self.data.edge_index,
                index=node_idx
            )
            
            # Extract node mask
            if hasattr(pyg_explanation, 'node_mask') and pyg_explanation.node_mask is not None:
                node_mask = pyg_explanation.node_mask.squeeze()
                # Get top-k nodes by importance
                top_k_values, top_k_indices = torch.topk(
                    node_mask, 
                    min(self.top_k_nodes, len(node_mask))
                )
                explanation_nodes = top_k_indices.tolist()
                node_importance = {
                    i: node_mask[i].item() 
                    for i in range(len(node_mask))
                }
            else:
                # Fallback: use computation graph
                comp_nodes, _ = self.get_computation_graph(node_idx)
                explanation_nodes = comp_nodes[:self.top_k_nodes].tolist()
                node_importance = {n: 1.0 for n in explanation_nodes}
            
            # Ensure target node is included
            if node_idx not in explanation_nodes:
                explanation_nodes = [node_idx] + explanation_nodes[:self.top_k_nodes - 1]
            
            # Get explanation edges
            explanation_edges = self._get_explanation_edges(explanation_nodes)
            
        except Exception as e:
            # Fallback on error
            comp_nodes, _ = self.get_computation_graph(node_idx)
            explanation_nodes = [node_idx] + comp_nodes[:self.top_k_nodes - 1].tolist()
            node_importance = {n: 1.0 / (i + 1) for i, n in enumerate(explanation_nodes)}
            explanation_edges = self._get_explanation_edges(explanation_nodes)
        
        # Compute metrics
        comp_graph_nodes, _ = self.get_computation_graph(node_idx)
        
        explanation = Explanation(
            target_node=node_idx,
            explanation_nodes=explanation_nodes,
            explanation_edges=explanation_edges,
            natural_language=f"GNNExplainer selected {len(explanation_nodes)} nodes as important for the prediction.",
            node_importance=node_importance,
            prediction=pred,
            prediction_confidence=conf,
            computation_graph_size=len(comp_graph_nodes),
            metadata={
                'method': 'gnnexplainer',
                'epochs': self.epochs,
                'lr': self.lr
            }
        )
        
        # Compute fidelity and sparsity
        explanation.sparsity = self.compute_sparsity(explanation)
        fid_pos, fid_neg = self.compute_fidelity(explanation)
        explanation.fidelity_positive = fid_pos
        explanation.fidelity_negative = fid_neg
        
        return explanation
    
    def _get_explanation_edges(
        self,
        explanation_nodes: List[int]
    ) -> List[Tuple[int, int]]:
        """Get edges between explanation nodes."""
        node_set = set(explanation_nodes)
        edges = []
        
        edge_index = self.data.edge_index
        for i in range(edge_index.size(1)):
            src, dst = edge_index[0, i].item(), edge_index[1, i].item()
            if src in node_set and dst in node_set:
                edges.append((src, dst))
        
        return edges
    
    @property
    def name(self) -> str:
        return "GNNExplainer"
