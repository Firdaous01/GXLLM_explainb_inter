"""
Simple Baseline Explainers

Random, Attention-based, and Node-only baselines.
"""

from typing import List, Tuple, Dict
import random

import torch
from torch import Tensor
from torch_geometric.data import Data

from .base_explainer import BaseExplainer, Explanation


class RandomExplainer(BaseExplainer):
    """
    Random baseline explainer.
    
    Randomly selects nodes from the computation graph as explanation.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        data: Data,
        num_hops: int = 2,
        top_k_nodes: int = 10,
        seed: int = 42,
        **kwargs
    ):
        super().__init__(model, data, num_hops, top_k_nodes)
        self.seed = seed
        random.seed(seed)
    
    def explain_node(
        self,
        node_idx: int,
        **kwargs
    ) -> Explanation:
        """Generate random explanation."""
        # Get model prediction
        pred, conf = self.get_node_prediction(node_idx)
        
        # Get computation graph
        comp_graph_nodes, _ = self.get_computation_graph(node_idx)
        comp_nodes_list = comp_graph_nodes.tolist()
        
        # Randomly sample nodes
        if node_idx in comp_nodes_list:
            comp_nodes_list.remove(node_idx)
        
        num_to_sample = min(self.top_k_nodes - 1, len(comp_nodes_list))
        sampled_nodes = random.sample(comp_nodes_list, num_to_sample)
        explanation_nodes = [node_idx] + sampled_nodes
        
        # Random importance
        node_importance = {n: random.random() for n in explanation_nodes}
        
        # Get edges
        explanation_edges = self._get_explanation_edges(explanation_nodes)
        
        explanation = Explanation(
            target_node=node_idx,
            explanation_nodes=explanation_nodes,
            explanation_edges=explanation_edges,
            natural_language="Random baseline: nodes were randomly selected.",
            node_importance=node_importance,
            prediction=pred,
            prediction_confidence=conf,
            computation_graph_size=len(comp_graph_nodes),
            metadata={'method': 'random', 'seed': self.seed}
        )
        
        explanation.sparsity = self.compute_sparsity(explanation)
        fid_pos, fid_neg = self.compute_fidelity(explanation)
        explanation.fidelity_positive = fid_pos
        explanation.fidelity_negative = fid_neg
        
        return explanation
    
    def _get_explanation_edges(
        self,
        explanation_nodes: List[int]
    ) -> List[Tuple[int, int]]:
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
        return "Random"


class AttentionExplainer(BaseExplainer):
    """
    Attention-based explainer for GAT models.
    
    Uses attention weights to determine node importance.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        data: Data,
        num_hops: int = 2,
        top_k_nodes: int = 10,
        attention_layer: int = -1,
        **kwargs
    ):
        super().__init__(model, data, num_hops, top_k_nodes)
        self.attention_layer = attention_layer
        
        # Check if model supports attention extraction
        self.supports_attention = hasattr(model, 'get_attention_weights')
    
    def explain_node(
        self,
        node_idx: int,
        **kwargs
    ) -> Explanation:
        """Generate attention-based explanation."""
        pred, conf = self.get_node_prediction(node_idx)
        comp_graph_nodes, _ = self.get_computation_graph(node_idx)
        
        if self.supports_attention:
            try:
                # Get attention weights
                neighbor_nodes, attention_scores = self.model.get_node_attention_scores(
                    self.data.x,
                    self.data.edge_index,
                    node_idx,
                    layer=self.attention_layer
                )
                
                # Sort by attention score
                sorted_indices = attention_scores.argsort(descending=True)
                top_neighbors = neighbor_nodes[sorted_indices[:self.top_k_nodes - 1]].tolist()
                
                explanation_nodes = [node_idx] + top_neighbors
                node_importance = {node_idx: 1.0}
                for i, n in enumerate(top_neighbors):
                    node_importance[n] = attention_scores[sorted_indices[i]].item()
                    
            except Exception as e:
                # Fallback to computation graph
                explanation_nodes = [node_idx] + comp_graph_nodes[:self.top_k_nodes - 1].tolist()
                node_importance = {n: 1.0 / (i + 1) for i, n in enumerate(explanation_nodes)}
        else:
            # Model doesn't support attention, use degree-based ranking
            explanation_nodes, node_importance = self._degree_based_selection(
                node_idx, comp_graph_nodes
            )
        
        explanation_edges = self._get_explanation_edges(explanation_nodes)
        
        explanation = Explanation(
            target_node=node_idx,
            explanation_nodes=explanation_nodes,
            explanation_edges=explanation_edges,
            natural_language=f"Attention-based selection of {len(explanation_nodes)} important nodes.",
            node_importance=node_importance,
            prediction=pred,
            prediction_confidence=conf,
            computation_graph_size=len(comp_graph_nodes),
            metadata={'method': 'attention', 'layer': self.attention_layer}
        )
        
        explanation.sparsity = self.compute_sparsity(explanation)
        fid_pos, fid_neg = self.compute_fidelity(explanation)
        explanation.fidelity_positive = fid_pos
        explanation.fidelity_negative = fid_neg
        
        return explanation
    
    def _degree_based_selection(
        self,
        node_idx: int,
        comp_graph_nodes: Tensor
    ) -> Tuple[List[int], Dict[int, float]]:
        """Fallback: select nodes by degree."""
        edge_index = self.data.edge_index
        degrees = {}
        
        for n in comp_graph_nodes.tolist():
            degree = ((edge_index[0] == n) | (edge_index[1] == n)).sum().item()
            degrees[n] = degree
        
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        explanation_nodes = [node_idx]
        
        for n, _ in sorted_nodes:
            if n != node_idx and len(explanation_nodes) < self.top_k_nodes:
                explanation_nodes.append(n)
        
        max_deg = max(degrees.values()) if degrees else 1
        node_importance = {n: degrees.get(n, 0) / max_deg for n in explanation_nodes}
        
        return explanation_nodes, node_importance
    
    def _get_explanation_edges(
        self,
        explanation_nodes: List[int]
    ) -> List[Tuple[int, int]]:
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
        return "Attention"


class NodeOnlyExplainer(BaseExplainer):
    """
    Node-only baseline explainer.
    
    Only uses the target node as explanation (minimal baseline).
    """
    
    def explain_node(
        self,
        node_idx: int,
        **kwargs
    ) -> Explanation:
        """Generate node-only explanation."""
        pred, conf = self.get_node_prediction(node_idx)
        comp_graph_nodes, _ = self.get_computation_graph(node_idx)
        
        explanation = Explanation(
            target_node=node_idx,
            explanation_nodes=[node_idx],
            explanation_edges=[],
            natural_language="Node-only baseline: only the target node is considered.",
            node_importance={node_idx: 1.0},
            prediction=pred,
            prediction_confidence=conf,
            computation_graph_size=len(comp_graph_nodes),
            metadata={'method': 'node_only'}
        )
        
        explanation.sparsity = self.compute_sparsity(explanation)
        fid_pos, fid_neg = self.compute_fidelity(explanation)
        explanation.fidelity_positive = fid_pos
        explanation.fidelity_negative = fid_neg
        
        return explanation
    
    @property
    def name(self) -> str:
        return "NodeOnly"
