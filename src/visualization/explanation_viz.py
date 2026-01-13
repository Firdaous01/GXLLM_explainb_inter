"""
Explanation Visualization

Visualize explanation subgraphs using NetworkX.
"""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

import sys
sys.path.append('..')
from ..models.explainers.base_explainer import Explanation


def visualize_explanation(
    explanation: Explanation,
    class_names: Optional[List[str]] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8),
    node_size: int = 500,
    show_importance: bool = True
) -> plt.Figure:
    """
    Visualize explanation subgraph using NetworkX.
    
    Args:
        explanation: Explanation to visualize
        class_names: Optional list of class names
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        node_size: Base node size
        show_importance: Whether to show node importance as size
        
    Returns:
        Matplotlib figure
    """
    # Create graph
    G = nx.DiGraph()
    
    # Add nodes
    for node in explanation.explanation_nodes:
        G.add_node(node)
    
    # Add edges
    for src, dst in explanation.explanation_edges:
        if src in G.nodes and dst in G.nodes:
            G.add_edge(src, dst)
    
    # Node colors
    node_colors = []
    for node in G.nodes():
        if node == explanation.target_node:
            node_colors.append('red')
        else:
            node_colors.append('lightgreen')
    
    # Node sizes based on importance
    if show_importance and explanation.node_importance:
        max_imp = max(explanation.node_importance.values()) or 1
        node_sizes = [
            node_size * (0.5 + 0.5 * explanation.node_importance.get(n, 0) / max_imp)
            for n in G.nodes()
        ]
    else:
        node_sizes = [node_size] * len(G.nodes())
    
    # Layout
    if len(G.nodes()) > 0:
        try:
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        except:
            pos = nx.circular_layout(G)
    else:
        pos = {}
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Draw graph
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.9
    )
    
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color='gray',
        arrows=True,
        arrowsize=15,
        alpha=0.6
    )
    
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=8,
        font_weight='bold'
    )
    
    # Legend
    legend_elements = [
        mpatches.Patch(color='red', label='Target Node'),
        mpatches.Patch(color='lightgreen', label='Explanation Nodes')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # Title
    if title is None:
        pred_str = f"Pred: {explanation.prediction}" if explanation.prediction is not None else ""
        title = f"Explanation for Node {explanation.target_node} {pred_str}"
    ax.set_title(title)
    
    ax.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_explanation_card(
    explanation: Explanation,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 8)
) -> plt.Figure:
    """
    Create an explanation card combining graph visualization with text.
    
    Args:
        explanation: Explanation to visualize
        class_names: Optional list of class names
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=figsize)
    
    # Graph subplot
    ax_graph = fig.add_subplot(1, 2, 1)
    
    # Create graph
    G = nx.DiGraph()
    for node in explanation.explanation_nodes:
        G.add_node(node)
    for src, dst in explanation.explanation_edges:
        if src in G.nodes and dst in G.nodes:
            G.add_edge(src, dst)
    
    # Colors and layout
    node_colors = ['red' if n == explanation.target_node else 'lightgreen' 
                   for n in G.nodes()]
    
    if len(G.nodes()) > 0:
        pos = nx.spring_layout(G, seed=42)
        nx.draw(G, pos, ax=ax_graph, node_color=node_colors,
               with_labels=True, node_size=400, font_size=8,
               arrows=True, edge_color='gray', alpha=0.9)
    
    ax_graph.set_title('Explanation Graph', fontsize=12, fontweight='bold')
    
    # Info subplot
    ax_info = fig.add_subplot(1, 2, 2)
    ax_info.axis('off')
    
    # Build info text
    info_lines = [
        f"Target Node: {explanation.target_node}",
        f"Prediction: {explanation.prediction}",
        f"Confidence: {explanation.prediction_confidence:.3f}" if explanation.prediction_confidence else "",
        "",
        f"Explanation Nodes: {len(explanation.explanation_nodes)}",
        f"Explanation Edges: {len(explanation.explanation_edges)}",
        "",
        "Metrics:",
        f"  Fidelity+: {explanation.fidelity_positive:.3f}" if explanation.fidelity_positive else "",
        f"  Fidelity-: {explanation.fidelity_negative:.3f}" if explanation.fidelity_negative else "",
        f"  Sparsity: {explanation.sparsity:.3f}" if explanation.sparsity else "",
    ]
    
    # Add natural language explanation
    if explanation.natural_language:
        info_lines.append("")
        info_lines.append("Explanation:")
        # Wrap long text
        wrapped = _wrap_text(explanation.natural_language, 50)
        info_lines.extend(wrapped)
    
    info_text = "\n".join([l for l in info_lines if l is not None])
    
    ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax_info.set_title('Explanation Details', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def _wrap_text(text: str, width: int) -> List[str]:
    """Wrap text to specified width."""
    words = text.split()
    lines = []
    current_line = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) + 1 <= width:
            current_line.append(word)
            current_length += len(word) + 1
        else:
            if current_line:
                lines.append("  " + " ".join(current_line))
            current_line = [word]
            current_length = len(word)
    
    if current_line:
        lines.append("  " + " ".join(current_line))
    
    return lines


def plot_node_importance(
    explanation: Explanation,
    top_k: int = 10,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot node importance scores as bar chart.
    
    Args:
        explanation: Explanation with node importance
        top_k: Number of top nodes to show
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if not explanation.node_importance:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No importance scores available",
               ha='center', va='center')
        return fig
    
    # Sort by importance
    sorted_nodes = sorted(
        explanation.node_importance.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]
    
    nodes = [str(n) for n, _ in sorted_nodes]
    scores = [s for _, s in sorted_nodes]
    
    # Highlight target node
    colors = ['red' if int(n) == explanation.target_node else 'steelblue' 
              for n in nodes]
    
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(nodes, scores, color=colors)
    
    ax.set_xlabel('Importance Score')
    ax.set_ylabel('Node Index')
    ax.set_title(f'Top-{top_k} Node Importance')
    ax.invert_yaxis()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
