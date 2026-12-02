import torch
import torch.nn as nn

class DependencyPredictor(nn.Module):
    """
    依赖关系预测头。
    参数:
        feature_extractor: 预训练的特征提取器，需要有 get_embedding 方法
        emb_dim: 样本嵌入的维度（整型）
        fingerprint_dim: 基因指纹向量的维度（整型）
        hidden_dims: 回归头隐藏层维度列表
        dropout: Dropout 比率
    """
    def __init__(self, feature_extractor, emb_dim, fingerprint_dim, hidden_dims=[256, 128], dropout=0.2):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.omics = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
        self.emb_dim = emb_dim
        self.fingerprint_dim = fingerprint_dim

        self.regressor = nn.Sequential(
            nn.Linear(emb_dim + fingerprint_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], 1)
        )

    def forward(self, input_x, batch_size, raw_expression, fingerprints):
        """
        input_x: list of 4 tensors [gex, meth, mut, cna], each shape [batch, modal_dim]
        batch_size: int
        raw_expression: gex tensor
        fingerprints: [batch, fingerprint_dim]
        """
        sample_emb = self.feature_extractor.get_embedding(
            input_x, batch_size, self.omics, raw_expression=raw_expression
        )  # [batch, emb_dim]
        combined = torch.cat([sample_emb, fingerprints], dim=1)
        return self.regressor(combined).squeeze()