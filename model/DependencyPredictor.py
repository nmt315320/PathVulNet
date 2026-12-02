import torch
import torch.nn as nn

class DependencyPredictor(nn.Module):
    """
    依赖关系预测头。
    参数:
        feature_extractor: 预训练的特征提取器，需要有 get_embedding 方法
        gene_fingerprints: 基因指纹矩阵 [num_genes, fingerprint_dim]
        emb_dim: 样本嵌入的维度（如果为 None，则尝试从 feature_extractor.latent_dim 获取）
        hidden_dims: 回归头隐藏层维度列表
        dropout: Dropout 比率
    """
    def __init__(self, feature_extractor, gene_fingerprints, emb_dim=None, hidden_dims=[256, 128], dropout=0.2):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.omics = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
        
        # 注册基因指纹矩阵（不参与梯度更新，自动跟随设备）
        self.register_buffer('gene_fingerprints', gene_fingerprints)  # shape [num_genes, fingerprint_dim]
        self.fingerprint_dim = gene_fingerprints.shape[1]
        
        # 获取样本嵌入维度
        if emb_dim is None:
            # 尝试从特征提取器中获取 latent_dim（需要 TransformedNet 中有该属性）
            if hasattr(feature_extractor, 'latent_dim'):
                self.emb_dim = feature_extractor.latent_dim
            else:
                raise ValueError("必须提供 emb_dim 或确保 feature_extractor 有 latent_dim 属性")
        else:
            self.emb_dim = emb_dim
        
        # 回归头
        self.regressor = nn.Sequential(
            nn.Linear(self.emb_dim + self.fingerprint_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], 1)
        )

    def forward(    self,    input_x,    batch_size,    raw_expression,    gene_idx=None,    fingerprints=None):
    
      sample_emb = self.feature_extractor.get_embedding(
        input_x,
        batch_size,
        self.omics,
        raw_expression=raw_expression
    )

    # Some versions may return tuple/list
      if isinstance(sample_emb, (tuple, list)):
          sample_emb = sample_emb[0]

    # Some versions may return dict
      if isinstance(sample_emb, dict):
          if "embedding" in sample_emb:
              sample_emb = sample_emb["embedding"]
          elif "sample_embedding" in sample_emb:
              sample_emb = sample_emb["sample_embedding"]
          else:
              raise RuntimeError(
                "get_embedding returned a dict but no recognized "
                "embedding key was found: "
                + str(sample_emb.keys())
            )

      if not torch.is_tensor(sample_emb):
          raise TypeError(
            "get_embedding must return a Tensor, tuple/list containing "
            "a Tensor, or dict containing an embedding Tensor. "
            f"Got: {type(sample_emb)}"
        )

    # 2. Get target gene fingerprints
      if fingerprints is not None:
          fps = fingerprints
      elif gene_idx is not None:
          fps = self.gene_fingerprints[gene_idx]
      else:
          raise ValueError(
            "Either gene_idx or fingerprints must be provided."
        )

      if not torch.is_tensor(fps):
          fps = torch.as_tensor(
            fps,
            dtype=sample_emb.dtype,
            device=sample_emb.device
        )
      else:
          fps = fps.to(
            device=sample_emb.device,
            dtype=sample_emb.dtype
        )

      if fps.ndim == 1:
          fps = fps.unsqueeze(0)

    # 3. Shape validation
      if sample_emb.ndim != 2:
          raise RuntimeError(
            f"Expected sample embedding to be 2D [batch, emb_dim], "
            f"but got shape {tuple(sample_emb.shape)}"
        )

      if sample_emb.shape[0] != fps.shape[0]:
          raise RuntimeError(
            "Batch mismatch between sample embeddings and fingerprints: "
            f"{sample_emb.shape[0]} vs {fps.shape[0]}"
        )

    # 4. Concatenate sample context and target fingerprint
      combined = torch.cat(
        [sample_emb, fps],
        dim=1
    )

      return self.regressor(combined).squeeze(-1)