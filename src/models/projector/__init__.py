"""
Embedding Projector Module

Provides projectors for mapping GNN embeddings to LLM space.
"""

from .mlp_projector import MLPProjector
from .attention_projector import AttentionProjector
from .projector_factory import ProjectorFactory

__all__ = [
    'MLPProjector',
    'AttentionProjector',
    'ProjectorFactory'
]
