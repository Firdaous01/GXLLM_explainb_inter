"""
Loss Functions for Projector Training

Implements alignment and contrastive losses for training the embedding projector.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def context_alignment_loss(
    projected_embeddings: Tensor,
    text_embeddings: Tensor,
    temperature: float = 1.0
) -> Tensor:
    """
    Compute context alignment loss between projected GNN and text embeddings.
    
    Uses cosine similarity to align projected embeddings with LLM text embeddings.
    
    Args:
        projected_embeddings: Projected GNN embeddings [batch, num_tokens, dim] or [batch, dim]
        text_embeddings: LLM text embeddings [batch, dim]
        temperature: Temperature for scaling
        
    Returns:
        Scalar alignment loss
    """
    # If projected has soft tokens, average them
    if projected_embeddings.dim() == 3:
        projected_embeddings = projected_embeddings.mean(dim=1)
    
    # Normalize embeddings
    proj_norm = F.normalize(projected_embeddings, p=2, dim=-1)
    text_norm = F.normalize(text_embeddings, p=2, dim=-1)
    
    # Compute cosine similarity
    similarity = (proj_norm * text_norm).sum(dim=-1)
    
    # Alignment loss: maximize similarity (minimize negative similarity)
    loss = -similarity.mean() / temperature
    
    return loss


def contrastive_loss(
    embeddings: Tensor,
    labels: Optional[Tensor] = None,
    temperature: float = 0.07,
    normalize: bool = True
) -> Tensor:
    """
    Compute InfoNCE contrastive loss.
    
    Preserves similarity structure in the projected embedding space.
    
    Args:
        embeddings: Embeddings [batch, dim]
        labels: Optional labels for supervised contrastive [batch]
        temperature: Temperature parameter
        normalize: Whether to L2-normalize embeddings
        
    Returns:
        Scalar contrastive loss
    """
    if normalize:
        embeddings = F.normalize(embeddings, p=2, dim=-1)
    
    batch_size = embeddings.size(0)
    
    # Compute similarity matrix
    similarity = torch.mm(embeddings, embeddings.t()) / temperature
    
    if labels is not None:
        # Supervised contrastive: positives are same-class samples
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.t()).float()
        # Remove self-similarity
        mask = mask - torch.eye(batch_size, device=mask.device)
    else:
        # Self-supervised: only self is positive (degenerate case)
        # Use all other samples as negatives
        mask = torch.zeros(batch_size, batch_size, device=embeddings.device)
    
    # Mask out self-similarity
    logits_mask = 1 - torch.eye(batch_size, device=embeddings.device)
    similarity = similarity * logits_mask
    
    # InfoNCE loss
    # For each sample, compute log softmax over all other samples
    log_prob = F.log_softmax(similarity, dim=1)
    
    if labels is not None and mask.sum() > 0:
        # Average over positive pairs
        loss = -(mask * log_prob).sum() / mask.sum()
    else:
        # Standard self-supervised: diagonal elements
        loss = -log_prob.diag().mean()
    
    return loss


def combined_projector_loss(
    projected_embeddings: Tensor,
    text_embeddings: Tensor,
    gnn_embeddings: Optional[Tensor] = None,
    labels: Optional[Tensor] = None,
    beta: float = 0.5,
    alignment_temp: float = 1.0,
    contrastive_temp: float = 0.07
) -> Tuple[Tensor, dict]:
    """
    Combined loss for projector training.
    
    Combines context alignment loss with contrastive loss.
    
    Args:
        projected_embeddings: Projected embeddings [batch, num_tokens, dim]
        text_embeddings: Text embeddings [batch, dim]
        gnn_embeddings: Original GNN embeddings for contrastive [batch, gnn_dim]
        labels: Optional labels for supervised contrastive
        beta: Weight for contrastive loss (alignment weight = 1 - beta)
        alignment_temp: Temperature for alignment loss
        contrastive_temp: Temperature for contrastive loss
        
    Returns:
        Tuple of (total_loss, loss_dict)
    """
    # Compute alignment loss
    align_loss = context_alignment_loss(
        projected_embeddings,
        text_embeddings,
        temperature=alignment_temp
    )
    
    # Compute contrastive loss
    if gnn_embeddings is not None:
        contrast_loss = contrastive_loss(
            gnn_embeddings,
            labels=labels,
            temperature=contrastive_temp
        )
    else:
        # Use projected embeddings for contrastive
        if projected_embeddings.dim() == 3:
            proj_flat = projected_embeddings.mean(dim=1)
        else:
            proj_flat = projected_embeddings
        
        contrast_loss = contrastive_loss(
            proj_flat,
            labels=labels,
            temperature=contrastive_temp
        )
    
    # Combined loss
    total_loss = (1 - beta) * align_loss + beta * contrast_loss
    
    loss_dict = {
        'total': total_loss.item(),
        'alignment': align_loss.item(),
        'contrastive': contrast_loss.item(),
        'beta': beta
    }
    
    return total_loss, loss_dict


class ProjectorLoss(nn.Module):
    """
    Module wrapper for projector training loss.
    
    Combines alignment and contrastive objectives.
    """
    
    def __init__(
        self,
        beta: float = 0.5,
        alignment_temp: float = 1.0,
        contrastive_temp: float = 0.07
    ):
        """
        Initialize loss module.
        
        Args:
            beta: Weight for contrastive loss
            alignment_temp: Temperature for alignment
            contrastive_temp: Temperature for contrastive
        """
        super().__init__()
        self.beta = beta
        self.alignment_temp = alignment_temp
        self.contrastive_temp = contrastive_temp
    
    def forward(
        self,
        projected_embeddings: Tensor,
        text_embeddings: Tensor,
        gnn_embeddings: Optional[Tensor] = None,
        labels: Optional[Tensor] = None
    ) -> Tuple[Tensor, dict]:
        """
        Compute combined loss.
        
        Args:
            projected_embeddings: Projected embeddings
            text_embeddings: Text embeddings
            gnn_embeddings: Optional GNN embeddings
            labels: Optional labels
            
        Returns:
            Tuple of (loss, loss_dict)
        """
        return combined_projector_loss(
            projected_embeddings=projected_embeddings,
            text_embeddings=text_embeddings,
            gnn_embeddings=gnn_embeddings,
            labels=labels,
            beta=self.beta,
            alignment_temp=self.alignment_temp,
            contrastive_temp=self.contrastive_temp
        )


def triplet_loss(
    anchor: Tensor,
    positive: Tensor,
    negative: Tensor,
    margin: float = 1.0
) -> Tensor:
    """
    Compute triplet loss.
    
    Args:
        anchor: Anchor embeddings [batch, dim]
        positive: Positive embeddings [batch, dim]
        negative: Negative embeddings [batch, dim]
        margin: Margin for triplet loss
        
    Returns:
        Scalar triplet loss
    """
    # Normalize
    anchor = F.normalize(anchor, p=2, dim=-1)
    positive = F.normalize(positive, p=2, dim=-1)
    negative = F.normalize(negative, p=2, dim=-1)
    
    # Compute distances
    pos_dist = (anchor - positive).pow(2).sum(dim=-1)
    neg_dist = (anchor - negative).pow(2).sum(dim=-1)
    
    # Triplet loss with margin
    loss = F.relu(pos_dist - neg_dist + margin)
    
    return loss.mean()
