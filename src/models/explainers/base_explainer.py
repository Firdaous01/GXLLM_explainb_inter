"""
Base Explainer

Abstract base class and data structures for graph explanation methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set, Tuple

import torch
from torch import Tensor
from torch_geometric.data import Data


@dataclass
class Explanation:
    """
    Data structure representing a graph explanation.
    
    Contains the explanation subgraph, natural language explanation,
    and explanation quality metrics.
    """
    
    # Core explanation data
    target_node: int
    explanation_nodes: List[int]  # Indices of nodes in explanation
    explanation_edges: List[Tuple[int, int]]  # Edges in explanation subgraph
    
    # Natural language explanation (from LLM)
    natural_language: Optional[str] = None
    
    # Node importance scores
    node_importance: Optional[Dict[int, float]] = None
    edge_importance: Optional[Dict[Tuple[int, int], float]] = None
    
    # Quality metrics
    fidelity_positive: Optional[float] = None
    fidelity_negative: Optional[float] = None
    sparsity: Optional[float] = None
    
    # Additional metadata
    prediction: Optional[int] = None
    prediction_confidence: Optional[float] = None
    computation_graph_size: Optional[int] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def num_explanation_nodes(self) -> int:
        """Number of nodes in explanation."""
        return len(self.explanation_nodes)
    
    @property
    def num_explanation_edges(self) -> int:
        """Number of edges in explanation."""
        return len(self.explanation_edges)
    
    def get_top_k_nodes(self, k: int = 5) -> List[int]:
        """
        Get top-k most important nodes.
        
        Args:
            k: Number of nodes to return
            
        Returns:
            List of node indices sorted by importance
        """
        if self.node_importance is None:
            return self.explanation_nodes[:k]
        
        sorted_nodes = sorted(
            self.node_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return [node for node, _ in sorted_nodes[:k]]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'target_node': self.target_node,
            'explanation_nodes': self.explanation_nodes,
            'explanation_edges': self.explanation_edges,
            'natural_language': self.natural_language,
            'node_importance': self.node_importance,
            'fidelity_positive': self.fidelity_positive,
            'fidelity_negative': self.fidelity_negative,
            'sparsity': self.sparsity,
            'prediction': self.prediction,
            'prediction_confidence': self.prediction_confidence,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Explanation':
        """Create from dictionary."""
        return cls(
            target_node=d['target_node'],
            explanation_nodes=d['explanation_nodes'],
            explanation_edges=d.get('explanation_edges', []),
            natural_language=d.get('natural_language'),
            node_importance=d.get('node_importance'),
            fidelity_positive=d.get('fidelity_positive'),
            fidelity_negative=d.get('fidelity_negative'),
            sparsity=d.get('sparsity'),
            prediction=d.get('prediction'),
            prediction_confidence=d.get('prediction_confidence'),
            metadata=d.get('metadata', {})
        )


class BaseExplainer(ABC):
    """
    Abstract base class for graph explanation methods.
    
    All explainer implementations must inherit from this class
    and implement the explain_node method.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        data: Data,
        num_hops: int = 2,
        top_k_nodes: int = 10,
        **kwargs
    ):
        """
        Initialize the explainer.
        
        Args:
            model: The GNN model to explain
            data: The graph data
            num_hops: Number of hops for computation graph
            top_k_nodes: Maximum nodes in explanation
            **kwargs: Additional arguments
        """
        self.model = model
        self.data = data
        self.num_hops = num_hops
        self.top_k_nodes = top_k_nodes
        
        # Store model in eval mode
        self.model.eval()
    
    @abstractmethod
    def explain_node(
        self,
        node_idx: int,
        **kwargs
    ) -> Explanation:
        """
        Generate explanation for a single node.
        
        Args:
            node_idx: Index of the node to explain
            **kwargs: Additional arguments
            
        Returns:
            Explanation object
        """
        pass
    
    def explain_batch(
        self,
        node_indices: List[int],
        **kwargs
    ) -> List[Explanation]:
        """
        Generate explanations for multiple nodes.
        
        Args:
            node_indices: List of node indices
            **kwargs: Additional arguments
            
        Returns:
            List of Explanation objects
        """
        return [
            self.explain_node(idx, **kwargs)
            for idx in node_indices
        ]
    
    def get_computation_graph(
        self,
        node_idx: int
    ) -> Tuple[Tensor, Tensor]:
        """
        Get the k-hop computation graph for a node.
        
        Args:
            node_idx: Target node index
            
        Returns:
            Tuple of (node_subset, subgraph_edge_index)
        """
        from torch_geometric.utils import k_hop_subgraph
        
        subset, edge_index, mapping, _ = k_hop_subgraph(
            node_idx=node_idx,
            num_hops=self.num_hops,
            edge_index=self.data.edge_index,
            relabel_nodes=False
        )
        
        return subset, edge_index
    
    def get_node_prediction(
        self,
        node_idx: int
    ) -> Tuple[int, float]:
        """
        Get the model's prediction for a node.
        
        Args:
            node_idx: Node index
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        with torch.no_grad():
            out = self.model(self.data.x, self.data.edge_index)
            probs = torch.softmax(out[node_idx], dim=0)
            pred = probs.argmax().item()
            conf = probs[pred].item()
        
        return pred, conf
    
    def compute_fidelity(
        self,
        explanation: Explanation
    ) -> Tuple[float, float]:
        """
        Compute fidelity metrics for an explanation.
        
        Args:
            explanation: Explanation to evaluate
            
        Returns:
            Tuple of (fidelity_positive, fidelity_negative)
        """
        from torch_geometric.utils import subgraph
        
        target_idx = explanation.target_node
        expl_nodes = torch.tensor(explanation.explanation_nodes)
        
        with torch.no_grad():
            # Original prediction
            orig_out = self.model(self.data.x, self.data.edge_index)
            orig_pred = orig_out[target_idx].argmax().item()
            
            # Fidelity+: prediction using only explanation subgraph
            if len(explanation.explanation_nodes) > 0:
                mask = torch.zeros(self.data.num_nodes, dtype=torch.bool)
                mask[expl_nodes] = True
                
                # Create masked features
                x_masked = self.data.x.clone()
                x_masked[~mask] = 0
                
                fid_pos_out = self.model(x_masked, self.data.edge_index)
                fid_pos_pred = fid_pos_out[target_idx].argmax().item()
                fidelity_pos = 1.0 if fid_pos_pred == orig_pred else 0.0
            else:
                fidelity_pos = 0.0
            
            # Fidelity-: prediction change when removing explanation
            x_remove = self.data.x.clone()
            if len(explanation.explanation_nodes) > 0:
                remove_nodes = [n for n in explanation.explanation_nodes if n != target_idx]
                if remove_nodes:
                    remove_mask = torch.tensor(remove_nodes)
                    x_remove[remove_mask] = 0
            
            fid_neg_out = self.model(x_remove, self.data.edge_index)
            fid_neg_pred = fid_neg_out[target_idx].argmax().item()
            fidelity_neg = 1.0 if fid_neg_pred != orig_pred else 0.0
        
        return fidelity_pos, fidelity_neg
    
    def compute_sparsity(
        self,
        explanation: Explanation
    ) -> float:
        """
        Compute sparsity of an explanation.
        
        Args:
            explanation: Explanation to evaluate
            
        Returns:
            Sparsity value (lower is sparser/better)
        """
        comp_graph_nodes, _ = self.get_computation_graph(explanation.target_node)
        comp_graph_size = len(comp_graph_nodes)
        
        if comp_graph_size == 0:
            return 0.0
        
        return len(explanation.explanation_nodes) / comp_graph_size
    
    @property
    def name(self) -> str:
        """Get explainer name."""
        return self.__class__.__name__
    
    def __repr__(self) -> str:
        return f"{self.name}(num_hops={self.num_hops}, top_k={self.top_k_nodes})"
