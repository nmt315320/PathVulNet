"""Interpretable pathway modules for sample- and target-specific explanations."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneExpressionEmbedding(nn.Module):
    """Embed each expression value while preserving gene identity."""

    def __init__(self, num_genes: int, latent_dim: int, dropout: float = 0.1):
        super().__init__()
        self.num_genes = num_genes
        self.latent_dim = latent_dim
        self.gene_identity = nn.Parameter(torch.empty(num_genes, latent_dim))
        nn.init.normal_(self.gene_identity, std=0.02)
        self.value_encoder = nn.Sequential(
            nn.Linear(1, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
        )
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        if expression.ndim != 2 or expression.shape[1] != self.num_genes:
            raise ValueError(
                f"Expected expression [batch, {self.num_genes}], got {tuple(expression.shape)}"
            )
        value_emb = self.value_encoder(expression.unsqueeze(-1))
        return self.norm(value_emb + self.gene_identity.unsqueeze(0))


class AttentionPathwayAggregator(nn.Module):
    """Aggregate genes within each pathway using pathway-specific attention."""

    def __init__(
        self,
        latent_dim: int,
        pathway_gene_map: Mapping[str, Sequence[int]],
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.pathway_ids = list(pathway_gene_map.keys())
        self.pathway_gene_map = OrderedDict(
            (pid, list(indices)) for pid, indices in pathway_gene_map.items()
        )
        hidden_dim = hidden_dim or max(latent_dim // 2, 16)
        self.shared_gene_score = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.pathway_queries = nn.Parameter(
            torch.empty(len(self.pathway_ids), latent_dim)
        )
        nn.init.normal_(self.pathway_queries, std=0.02)
        self.scale = latent_dim ** -0.5

    def forward(
        self, gene_embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pathway_embeddings: List[torch.Tensor] = []
        gene_weights: Dict[str, torch.Tensor] = {}

        for pathway_index, (pathway_id, gene_indices) in enumerate(
            self.pathway_gene_map.items()
        ):
            genes = gene_embeddings[:, gene_indices, :]
            shared_logits = self.shared_gene_score(genes).squeeze(-1)
            query = self.pathway_queries[pathway_index]
            query_logits = torch.einsum("bnd,d->bn", genes, query) * self.scale
            weights = torch.softmax(shared_logits + query_logits, dim=1)
            pathway_embedding = torch.sum(genes * weights.unsqueeze(-1), dim=1)
            pathway_embeddings.append(pathway_embedding)
            gene_weights[pathway_id] = weights

        return torch.stack(pathway_embeddings, dim=1), gene_weights


class HierarchyAwarePathwayLayer(nn.Module):
    """Pathway self-attention with Reactome additive bias and optional hard mask."""

    def __init__(self, latent_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if latent_dim % num_heads != 0:
            raise ValueError("latent_dim must be divisible by num_heads")
        self.attention = nn.MultiheadAttention(
            latent_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        self.norm2 = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        pathways: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        hierarchy_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_mask = None
        if attention_bias is not None:
            attn_mask = attention_bias.to(device=pathways.device, dtype=pathways.dtype)
        if hierarchy_mask is not None:
            allowed = hierarchy_mask.to(device=pathways.device, dtype=torch.bool)
            hard_mask = torch.zeros_like(allowed, dtype=pathways.dtype)
            hard_mask = hard_mask.masked_fill(~allowed, float("-inf"))
            attn_mask = hard_mask if attn_mask is None else attn_mask + hard_mask

        attended, weights = self.attention(
            pathways,
            pathways,
            pathways,
            attn_mask=attn_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        pathways = self.norm1(pathways + self.dropout(attended))
        pathways = self.norm2(pathways + self.dropout(self.ffn(pathways)))
        return pathways, weights


class SamplePathwayReadout(nn.Module):
    """Learn sample-specific pathway weights instead of mean pooling."""

    def __init__(self, latent_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or max(latent_dim // 2, 16)
        self.score = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pathway_embeddings: torch.Tensor):
        logits = self.score(pathway_embeddings).squeeze(-1)
        weights = torch.softmax(logits, dim=1)
        context = torch.sum(pathway_embeddings * weights.unsqueeze(-1), dim=1)
        return context, weights


class TargetAwarePathwayAttention(nn.Module):
    """Condition pathway importance on the dependency target gene."""

    def __init__(
        self,
        pathway_dim: int,
        fingerprint_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.pathway_projection = nn.Linear(pathway_dim, hidden_dim)
        self.target_projection = nn.Linear(fingerprint_dim, hidden_dim)
        self.score = nn.Sequential(nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(
        self,
        pathway_embeddings: torch.Tensor,
        target_fingerprint: torch.Tensor,
        pathway_mask: Optional[torch.Tensor] = None,
    ):
        pathway_state = self.pathway_projection(pathway_embeddings)
        target_state = self.target_projection(target_fingerprint).unsqueeze(1)
        logits = self.score(pathway_state + target_state).squeeze(-1)
        if pathway_mask is not None:
            logits = logits.masked_fill(~pathway_mask.bool(), float("-inf"))
        weights = torch.softmax(logits, dim=1)
        context = torch.sum(pathway_embeddings * weights.unsqueeze(-1), dim=1)
        return context, weights


class PathwayPriorEncoder(nn.Module):
    """End-to-end interpretable expression-to-pathway encoder."""

    def __init__(
        self,
        num_genes: int,
        latent_dim: int,
        pathway_gene_map: Mapping[str, Sequence[int]],
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        attention_bias: Optional[torch.Tensor] = None,
        hierarchy_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.pathway_ids = list(pathway_gene_map.keys())
        self.gene_encoder = GeneExpressionEmbedding(num_genes, latent_dim, dropout)
        self.pathway_aggregator = AttentionPathwayAggregator(
            latent_dim, pathway_gene_map
        )
        self.layers = nn.ModuleList([
            HierarchyAwarePathwayLayer(latent_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.sample_readout = SamplePathwayReadout(latent_dim)
        self.register_buffer(
            "attention_bias",
            attention_bias if attention_bias is not None else None,
            persistent=True,
        )
        self.register_buffer(
            "hierarchy_mask",
            hierarchy_mask if hierarchy_mask is not None else None,
            persistent=True,
        )

    def forward(self, expression: torch.Tensor, return_details: bool = False):
        gene_embeddings = self.gene_encoder(expression)
        pathway_embeddings, gene_weights = self.pathway_aggregator(gene_embeddings)
        attention_weights = []
        for layer in self.layers:
            pathway_embeddings, layer_attention = layer(
                pathway_embeddings,
                attention_bias=self.attention_bias,
                hierarchy_mask=self.hierarchy_mask,
            )
            attention_weights.append(layer_attention)
        sample_context, sample_pathway_weights = self.sample_readout(pathway_embeddings)

        if not return_details:
            return sample_context
        return {
            "sample_context": sample_context,
            "pathway_embeddings": pathway_embeddings,
            "sample_pathway_weights": sample_pathway_weights,
            "gene_weights": gene_weights,
            "pathway_attention": attention_weights,
            "pathway_ids": self.pathway_ids,
        }
