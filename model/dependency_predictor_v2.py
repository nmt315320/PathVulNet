"""
dependency_predictor_v2.py

Pathway-aware Dependency Predictor
"""

import torch
import torch.nn as nn


class GeneTargetEncoder(nn.Module):
    def __init__(self, gene_feature_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(gene_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, x):
        return self.encoder(x)


class PathwayAttentionFusion(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, gene_embedding, pathway_embedding):
        query = gene_embedding.unsqueeze(1)

        output, attention = self.attention(
            query,
            pathway_embedding,
            pathway_embedding,
            need_weights=True
        )

        output = output.squeeze(1)

        return self.norm(output + gene_embedding), attention


class DependencyPredictorV2(nn.Module):

    def __init__(
        self,
        sample_dim,
        gene_feature_dim,
        pathway_dim,
        hidden_dim=256,
        num_heads=4,
        dropout=0.3
    ):
        super().__init__()

        self.sample_encoder = nn.Sequential(
            nn.Linear(sample_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )

        self.gene_encoder = GeneTargetEncoder(
            gene_feature_dim,
            hidden_dim,
            dropout
        )

        self.pathway_projection = nn.Linear(
            pathway_dim,
            hidden_dim
        )

        self.pathway_attention = PathwayAttentionFusion(
            hidden_dim,
            num_heads
        )

        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(
        self,
        sample_embedding,
        target_gene_embedding,
        pathway_embedding
    ):

        sample_feature = self.sample_encoder(sample_embedding)

        gene_feature = self.gene_encoder(
            target_gene_embedding
        )

        pathway_feature = self.pathway_projection(
            pathway_embedding
        )

        gene_pathway_feature, attention = (
            self.pathway_attention(
                gene_feature,
                pathway_feature
            )
        )

        fused = torch.cat(
            [
                sample_feature,
                gene_pathway_feature
            ],
            dim=-1
        )

        dependency = self.predictor(fused)

        return {
            "dependency": dependency,
            "attention": attention,
            "sample_feature": sample_feature,
            "gene_feature": gene_feature,
            "gene_pathway_feature": gene_pathway_feature
        }


if __name__ == "__main__":
    model = DependencyPredictorV2(
        sample_dim=64,
        gene_feature_dim=256,
        pathway_dim=64
    )

    out = model(
        torch.randn(8,64),
        torch.randn(8,256),
        torch.randn(8,128,64)
    )

    print(out["dependency"].shape)
