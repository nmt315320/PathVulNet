import torch
import torch.nn as nn

class DependencyHead(nn.Module):
    """
    依赖预测头：输入多组学表征 + 目标基因的指纹，输出该基因的依赖分数（标量）。
    """
    def __init__(self, pretrained_encoder, gene_fingerprints, fingerprint_dim=3115, hidden_dim=128):
        """
        pretrained_encoder: 训练好的 TransformedNet (特征提取器)
        gene_fingerprints: torch.Tensor of shape (num_genes, fingerprint_dim)
        """
        super().__init__()
        self.encoder = pretrained_encoder
        # 冻结编码器
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.gene_fingerprints = nn.Parameter(gene_fingerprints, requires_grad=False)

        # 投影模块：将细胞-基因联合表征映射到依赖分数
        self.fingerprint_proj = nn.Linear(fingerprint_dim, hidden_dim)
        self.combined_proj = nn.Sequential(
            nn.Linear(self.encoder.latent_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, omics, batch_size, omics_dict, raw_expression, gene_idx):
        """
        omics: list of tensors, each (batch, n_features)
        gene_idx: tensor of shape (batch,) containing indices of target genes
        """
        # 1. 获取多组学嵌入 (batch, latent_dim)
        emb, _, _ = self.encoder.get_embedding(omics, batch_size, omics_dict,
                                               raw_expression=raw_expression,
                                               return_modalities=False)
        # 2. 获取对应基因的指纹 (batch, fingerprint_dim)
        fp = self.gene_fingerprints[gene_idx]   # shape (batch, fp_dim)
        fp_proj = self.fingerprint_proj(fp)      # (batch, hidden_dim)
        # 3. 拼接并回归
        combined = torch.cat([emb, fp_proj], dim=1)
        score = self.combined_proj(combined).squeeze(1)   # (batch,)
        return score