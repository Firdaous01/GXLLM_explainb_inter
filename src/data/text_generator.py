"""
Text Generator for Graph Nodes

Generates natural language descriptions for graph nodes based on dataset type.
Supports citation networks, Wikipedia articles, and e-commerce products.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import random

import torch
from torch import Tensor
from torch_geometric.data import Data


@dataclass
class NodeDescription:
    """Container for a node's text description."""
    node_idx: int
    text: str
    class_name: str
    context: Optional[str] = None
    neighbor_texts: Optional[List[str]] = None


class TextGenerator:
    """
    Generates natural language descriptions for graph nodes.

    Supports citation networks only:
    - CORA: Machine Learning paper descriptions
    - CiteSeer: Computer Science paper descriptions
    - PubMed: Medical research paper descriptions
    """
    
    # Templates for citation networks (only dataset type used in this project)
    TEMPLATES = {
        'citation': {
            'simple': "This paper discusses research in {class_name}.",
            'detailed': "This is a research paper in the field of {class_name}. "
                       "It covers topics related to {class_desc}.",
            'with_context': "This paper on {class_name} relates to {num_neighbors} "
                           "other works in the citation network.",
            'neighbor_aware': "This {class_name} paper is connected to research in: {neighbor_classes}."
        }
    }
    
    # Class descriptions for citation networks only
    CLASS_DESCRIPTIONS = {
        # CORA - Machine Learning Topics
        'Case_Based': 'case-based reasoning and knowledge retrieval',
        'Genetic_Algorithms': 'evolutionary computation and optimization',
        'Neural_Networks': 'deep learning and neural architectures',
        'Probabilistic_Methods': 'statistical models and probabilistic inference',
        'Reinforcement_Learning': 'decision making and reward optimization',
        'Rule_Learning': 'symbolic learning and rule extraction',
        'Theory': 'theoretical foundations of machine learning',

        # CiteSeer - Computer Science Areas
        'Agents': 'autonomous agents and multi-agent systems',
        'AI': 'artificial intelligence and cognitive computing',
        'DB': 'database systems and data management',
        'IR': 'information retrieval and search systems',
        'ML': 'machine learning algorithms and applications',
        'HCI': 'human-computer interaction and user interfaces',

        # PubMed - Diabetes Research
        'Diabetes_Mellitus_Experimental': 'experimental diabetes research',
        'Diabetes_Mellitus_Type_1': 'type 1 diabetes treatment and management',
        'Diabetes_Mellitus_Type_2': 'type 2 diabetes research and prevention',
    }
    
    def __init__(
        self,
        data: Data,
        dataset_type: str,
        class_names: List[str],
        template_style: str = 'detailed'
    ):
        """
        Initialize the text generator.
        
        Args:
            data: PyG Data object
            dataset_type: Type of dataset ('citation', 'wikipedia', etc.)
            class_names: List of class names
            template_style: Template style to use
        """
        self.data = data
        self.dataset_type = dataset_type
        self.class_names = class_names
        self.template_style = template_style
        
        # Build neighbor index for context
        self._neighbor_cache: Dict[int, List[int]] = {}
    
    def get_class_name(self, node_idx: int) -> str:
        """Get the class name for a node."""
        label = self.data.y[node_idx].item()
        return self.class_names[label]
    
    def get_class_description(self, class_name: str) -> str:
        """Get a detailed description for a class."""
        return self.CLASS_DESCRIPTIONS.get(
            class_name, 
            f'{class_name.lower().replace("_", " ")} research'
        )
    
    def get_neighbors(self, node_idx: int) -> List[int]:
        """Get neighbor node indices."""
        if node_idx not in self._neighbor_cache:
            edge_index = self.data.edge_index
            # Find edges where node_idx is source or target
            mask_src = edge_index[0] == node_idx
            mask_tgt = edge_index[1] == node_idx
            
            neighbors_from_src = edge_index[1][mask_src].tolist()
            neighbors_from_tgt = edge_index[0][mask_tgt].tolist()
            
            neighbors = list(set(neighbors_from_src + neighbors_from_tgt))
            self._neighbor_cache[node_idx] = neighbors
        
        return self._neighbor_cache[node_idx]
    
    def generate_single(
        self,
        node_idx: int,
        include_context: bool = False,
        include_neighbors: bool = False
    ) -> NodeDescription:
        """
        Generate text description for a single node.
        
        Args:
            node_idx: Index of the node
            include_context: Whether to include neighbor count context
            include_neighbors: Whether to include neighbor class information
            
        Returns:
            NodeDescription with generated text
        """
        class_name = self.get_class_name(node_idx)
        class_desc = self.get_class_description(class_name)
        neighbors = self.get_neighbors(node_idx)
        
        # Select template based on options
        if include_neighbors and neighbors:
            template_key = 'neighbor_aware'
            neighbor_classes = list(set([
                self.get_class_name(n) for n in neighbors[:5]
            ]))
            neighbor_classes_str = ', '.join(neighbor_classes[:3])
            
            template = self.TEMPLATES[self.dataset_type][template_key]
            text = template.format(
                class_name=class_name.replace('_', ' '),
                neighbor_classes=neighbor_classes_str.replace('_', ' ')
            )
        elif include_context:
            template_key = 'with_context'
            template = self.TEMPLATES[self.dataset_type][template_key]
            text = template.format(
                class_name=class_name.replace('_', ' '),
                num_neighbors=len(neighbors)
            )
        else:
            template_key = self.template_style
            template = self.TEMPLATES[self.dataset_type][template_key]
            text = template.format(
                class_name=class_name.replace('_', ' '),
                class_desc=class_desc
            )
        
        return NodeDescription(
            node_idx=node_idx,
            text=text,
            class_name=class_name,
            context=f"{len(neighbors)} neighbors" if include_context else None,
            neighbor_texts=None
        )
    
    def generate_batch(
        self,
        node_indices: List[int],
        include_context: bool = False,
        include_neighbors: bool = False
    ) -> List[NodeDescription]:
        """
        Generate text descriptions for a batch of nodes.
        
        Args:
            node_indices: List of node indices
            include_context: Whether to include context
            include_neighbors: Whether to include neighbor information
            
        Returns:
            List of NodeDescription objects
        """
        return [
            self.generate_single(idx, include_context, include_neighbors)
            for idx in node_indices
        ]
    
    def generate_with_neighbors(
        self,
        node_idx: int,
        max_neighbors: int = 5
    ) -> NodeDescription:
        """
        Generate text for a node including descriptions of its neighbors.
        
        Args:
            node_idx: Index of the target node
            max_neighbors: Maximum number of neighbor descriptions to include
            
        Returns:
            NodeDescription with neighbor texts
        """
        # Generate target node description
        desc = self.generate_single(node_idx, include_neighbors=True)
        
        # Generate neighbor descriptions
        neighbors = self.get_neighbors(node_idx)[:max_neighbors]
        neighbor_texts = [
            self.generate_single(n).text for n in neighbors
        ]
        
        desc.neighbor_texts = neighbor_texts
        return desc
    
    def generate_context_prompt(
        self,
        node_idx: int,
        num_hops: int = 2,
        max_context_nodes: int = 10
    ) -> str:
        """
        Generate a context-rich prompt for LLM-based explanation.
        
        Args:
            node_idx: Target node index
            num_hops: Number of hops for context
            max_context_nodes: Maximum context nodes to include
            
        Returns:
            Formatted prompt string
        """
        from torch_geometric.utils import k_hop_subgraph
        
        # Get k-hop subgraph
        subset, edge_index, mapping, _ = k_hop_subgraph(
            node_idx=node_idx,
            num_hops=num_hops,
            edge_index=self.data.edge_index,
            relabel_nodes=False
        )
        
        # Target node description
        target_desc = self.generate_single(node_idx)
        
        # Context node descriptions (excluding target)
        context_nodes = [n.item() for n in subset if n.item() != node_idx]
        context_nodes = context_nodes[:max_context_nodes]
        context_descs = [self.generate_single(n) for n in context_nodes]
        
        # Build prompt
        prompt = f"Target Node:\n{target_desc.text}\n\n"
        prompt += "Connected Nodes:\n"
        for i, desc in enumerate(context_descs, 1):
            prompt += f"{i}. {desc.text}\n"
        
        return prompt
    
    def get_all_texts(
        self,
        node_indices: Optional[List[int]] = None
    ) -> List[str]:
        """
        Get plain text descriptions for nodes.
        
        Args:
            node_indices: Specific nodes to generate for, or None for all
            
        Returns:
            List of text strings
        """
        if node_indices is None:
            node_indices = list(range(self.data.num_nodes))
        
        return [self.generate_single(idx).text for idx in node_indices]
    
    @classmethod
    def from_dataset_loader(
        cls,
        loader,
        template_style: str = 'detailed'
    ) -> 'TextGenerator':
        """
        Create TextGenerator from a DatasetLoader.
        
        Args:
            loader: DatasetLoader instance
            template_style: Style of templates to use
            
        Returns:
            TextGenerator instance
        """
        return cls(
            data=loader.data,
            dataset_type=loader.info.dataset_type,
            class_names=loader.info.class_names,
            template_style=template_style
        )
