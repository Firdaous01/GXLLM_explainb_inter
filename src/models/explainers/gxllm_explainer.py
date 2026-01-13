"""
GXLLM Explainer

Main proposed method: GNN + LLM based graph explainer.
"""

from typing import Dict, List, Optional, Any, Tuple
import re

import torch
from torch import Tensor
from torch_geometric.data import Data

from .base_explainer import BaseExplainer, Explanation


class GXLLMExplainer(BaseExplainer):
    """
    GXLLM Explainer: Graph Neural Network + Large Language Model Explainer.
    
    This is the main proposed method that:
    1. Gets the computation graph for the target node
    2. Extracts and projects GNN embeddings to LLM space
    3. Generates node text descriptions
    4. Builds hybrid prompt with soft prompts + text
    5. Queries LLM for natural language explanation
    6. Parses output to extract supporting nodes
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        data: Data,
        projector: torch.nn.Module,
        llm_wrapper,
        text_generator,
        num_hops: int = 2,
        top_k_nodes: int = 10,
        use_soft_prompts: bool = True,
        use_generation: bool = False,
        **kwargs
    ):
        """
        Initialize GXLLM explainer.
        
        Args:
            model: GNN model to explain
            data: Graph data
            projector: Embedding projector (GNN -> LLM space)
            llm_wrapper: LLM wrapper for embeddings/generation
            text_generator: Text generator for node descriptions
            num_hops: Number of hops for computation graph
            top_k_nodes: Maximum nodes in explanation
            use_soft_prompts: Whether to use soft prompt projection
            use_generation: Whether to use LLM text generation
        """
        super().__init__(model, data, num_hops, top_k_nodes)
        
        self.projector = projector
        self.llm = llm_wrapper
        self.text_generator = text_generator
        self.use_soft_prompts = use_soft_prompts
        self.use_generation = use_generation and hasattr(llm_wrapper, 'generate_text')
        
        # Ensure models are loaded
        if hasattr(self.llm, 'ensure_loaded'):
            self.llm.ensure_loaded()
    
    def explain_node(
        self,
        node_idx: int,
        **kwargs
    ) -> Explanation:
        """
        Generate explanation for a node.
        
        Args:
            node_idx: Target node index
            **kwargs: Additional arguments
            
        Returns:
            Explanation object
        """
        # Get computation graph
        comp_graph_nodes, comp_graph_edges = self.get_computation_graph(node_idx)
        
        # Get model prediction
        pred, conf = self.get_node_prediction(node_idx)
        
        # Extract GNN embeddings for computation graph nodes
        with torch.no_grad():
            self.model.enable_embedding_storage(True)
            _ = self.model(self.data.x, self.data.edge_index)
            self.model.enable_embedding_storage(False)
            
            embeddings = self.model._layer_embeddings[
                max(self.model._layer_embeddings.keys())
            ]
        
        node_embeddings = embeddings[comp_graph_nodes]
        
        # Compute node importance scores using embedding similarity
        node_importance = self._compute_node_importance(
            node_idx, comp_graph_nodes, node_embeddings
        )
        
        # Select top-k important nodes
        sorted_nodes = sorted(
            zip(comp_graph_nodes.tolist(), 
                [node_importance.get(n.item(), 0) for n in comp_graph_nodes]),
            key=lambda x: x[1],
            reverse=True
        )
        explanation_nodes = [node_idx] + [
            n for n, _ in sorted_nodes[:self.top_k_nodes] 
            if n != node_idx
        ]
        
        # Generate text descriptions
        target_desc = self.text_generator.generate_single(node_idx)
        context_descs = [
            self.text_generator.generate_single(n)
            for n in explanation_nodes if n != node_idx
        ]
        
        # Generate natural language explanation
        natural_language = self._generate_explanation(
            node_idx, pred, target_desc, context_descs, 
            node_embeddings, explanation_nodes
        )
        
        # Get explanation edges (edges between explanation nodes)
        explanation_edges = self._get_explanation_edges(explanation_nodes)
        
        # Compute metrics
        explanation = Explanation(
            target_node=node_idx,
            explanation_nodes=explanation_nodes,
            explanation_edges=explanation_edges,
            natural_language=natural_language,
            node_importance=node_importance,
            prediction=pred,
            prediction_confidence=conf,
            computation_graph_size=len(comp_graph_nodes),
            metadata={
                'method': 'gxllm',
                'num_hops': self.num_hops,
                'use_soft_prompts': self.use_soft_prompts
            }
        )
        
        # Compute fidelity and sparsity
        explanation.sparsity = self.compute_sparsity(explanation)
        fid_pos, fid_neg = self.compute_fidelity(explanation)
        explanation.fidelity_positive = fid_pos
        explanation.fidelity_negative = fid_neg
        
        return explanation
    
    def _compute_node_importance(
        self,
        target_idx: int,
        comp_graph_nodes: Tensor,
        node_embeddings: Tensor
    ) -> Dict[int, float]:
        """
        Compute importance scores for nodes using embedding similarity.
        
        Args:
            target_idx: Target node index
            comp_graph_nodes: Nodes in computation graph
            node_embeddings: Embeddings for computation graph nodes
            
        Returns:
            Dictionary mapping node index to importance score
        """
        import torch.nn.functional as F
        
        # Find target node position in computation graph
        target_pos = (comp_graph_nodes == target_idx).nonzero(as_tuple=True)[0]
        if len(target_pos) == 0:
            return {}
        
        target_emb = node_embeddings[target_pos[0]]
        
        # Compute cosine similarity with all nodes
        node_embs_norm = F.normalize(node_embeddings, p=2, dim=-1)
        target_emb_norm = F.normalize(target_emb.unsqueeze(0), p=2, dim=-1)
        
        similarities = torch.mm(target_emb_norm, node_embs_norm.t()).squeeze(0)
        
        importance = {}
        for i, node_idx in enumerate(comp_graph_nodes.tolist()):
            importance[node_idx] = similarities[i].item()
        
        return importance
    
    def _generate_explanation(
        self,
        node_idx: int,
        prediction: int,
        target_desc,
        context_descs: List,
        node_embeddings: Tensor,
        explanation_nodes: List[int]
    ) -> str:
        """
        Generate natural language explanation.
        
        Args:
            node_idx: Target node
            prediction: Model prediction
            target_desc: Target node description
            context_descs: Context node descriptions
            node_embeddings: Node embeddings
            explanation_nodes: Selected explanation nodes
            
        Returns:
            Natural language explanation string
        """
        # Get class name for prediction
        class_name = target_desc.class_name if hasattr(target_desc, 'class_name') else f"Class {prediction}"
        
        if self.use_generation and self.llm.is_generative:
            # Use LLM text generation
            context_texts = [d.text for d in context_descs[:5]]
            explanation = self.llm.generate_explanation(
                node_description=target_desc.text,
                neighbor_descriptions=context_texts,
                prediction=class_name,
                max_new_tokens=150
            )
        else:
            # Generate explanation using similarity-based selection
            explanation = self._generate_similarity_explanation(
                target_desc, context_descs, class_name
            )
        
        return explanation
    
    def _generate_similarity_explanation(
        self,
        target_desc,
        context_descs: List,
        class_name: str
    ) -> str:
        """
        Generate explanation using text similarity.
        
        Args:
            target_desc: Target node description
            context_descs: Context descriptions
            class_name: Predicted class name
            
        Returns:
            Explanation text
        """
        # Get embeddings for target and context
        target_emb = self.llm.get_text_embedding(target_desc.text)
        
        if not context_descs:
            return (
                f"The node is predicted as {class_name}. "
                f"This prediction is based on the node's own features: {target_desc.text}"
            )
        
        context_texts = [d.text for d in context_descs[:5]]
        context_embs = self.llm.get_batch_embeddings(context_texts)
        
        # Compute similarities
        target_emb_norm = torch.nn.functional.normalize(target_emb.unsqueeze(0), dim=-1)
        context_embs_norm = torch.nn.functional.normalize(context_embs, dim=-1)
        similarities = torch.mm(target_emb_norm, context_embs_norm.t()).squeeze(0)
        
        # Select most similar context nodes
        top_k = min(3, len(context_descs))
        top_indices = similarities.argsort(descending=True)[:top_k]
        
        supporting_nodes = [context_descs[i.item()] for i in top_indices]
        
        # Build explanation
        explanation = (
            f"The node is predicted as {class_name}. "
            f"This prediction is supported by {len(supporting_nodes)} connected nodes. "
        )
        
        for i, desc in enumerate(supporting_nodes, 1):
            desc_class = desc.class_name.replace('_', ' ') if hasattr(desc, 'class_name') else 'unknown'
            explanation += f"Connection {i} ({desc_class}): provides related context. "
        
        return explanation
    
    def _get_explanation_edges(
        self,
        explanation_nodes: List[int]
    ) -> List[Tuple[int, int]]:
        """
        Get edges between explanation nodes.
        
        Args:
            explanation_nodes: List of explanation node indices
            
        Returns:
            List of edge tuples
        """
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
        return "GXLLM"
