#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepDEP 训练脚本 - 自动适配维度不匹配的模态
"""

import os
import sys
import json
import random
import copy
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

# ==================== 1. 数据集 ====================
class TCGA_Dataset(Dataset):
    def __init__(self, gex_file, methy_file, mut_file, cna_file, sample_list=None):
        self.data = {}
        for name, path in [('gex', gex_file), ('methy', methy_file), ('mut', mut_file), ('cna', cna_file)]:
            df = pd.read_csv(path, index_col=0)
            if sample_list and os.path.exists(sample_list):
                samples = pd.read_csv(sample_list, header=None)[0].tolist()
                matched = df.index.intersection(samples)
                if len(matched) > 0:
                    df = df.loc[matched]
                else:
                    print(f"Warning: No samples from list matched {name}, using all {len(df)} samples.")
            self.data[name] = torch.from_numpy(df.values).float()
            print(f"{name} shape: {self.data[name].shape}")
        n = self.data['gex'].shape[0]
        if n == 0:
            raise RuntimeError("No samples found. Check data files.")
        self.n_samples = n
        print(f"TCGA dataset: {n} samples\n")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return [self.data['gex'][idx], self.data['methy'][idx],
                self.data['mut'][idx], self.data['cna'][idx]]

class DepMap_Dataset(Dataset):
    def __init__(self, omics_dir, dependency_file):
        files = {'gex':'expression.csv', 'methy':'methylation.csv',
                 'mut':'mutation.csv', 'cna':'cnv.csv'}
        omics = {}
        cell_sets = []
        for key, fname in files.items():
            path = os.path.join(omics_dir, fname)
            df = pd.read_csv(path, index_col=0)
            omics[key] = df
            cell_sets.append(set(df.index))
            print(f"{key} shape: {df.shape}")
        dep = pd.read_csv(dependency_file, index_col=0)
        print(f"dependency shape: {dep.shape}")
        cell_sets.append(set(dep.index))
        common = sorted(set.intersection(*cell_sets))
        if not common:
            raise ValueError("No common cell lines")
        print(f"Common cell lines: {len(common)}")
        self.omics = {k: torch.from_numpy(omics[k].loc[common].values).float() for k in files}
        self.dep = torch.from_numpy(dep.loc[common].values).float()
        self.genes = dep.columns.tolist()
        self.n_cells = len(common)
        print(f"DepMap dataset: {self.n_cells} cells, {len(self.genes)} genes\n")

    def __len__(self):
        return self.n_cells * len(self.genes)

    def __getitem__(self, idx):
        cell = idx // len(self.genes)
        gene = idx % len(self.genes)
        omics_dict = {k: self.omics[k][cell] for k in ['gex','methy','mut','cna']}
        return omics_dict, self.dep[cell, gene], gene


class CellGeneSubset(Dataset):
    """按细胞系切分后，展开该组细胞的全部基因依赖配对。"""
    def __init__(self, base_dataset, cell_indices):
        self.base_dataset = base_dataset
        self.cell_indices = np.asarray(cell_indices, dtype=np.int64)
        self.n_genes = len(base_dataset.genes)

    def __len__(self):
        return len(self.cell_indices) * self.n_genes

    def __getitem__(self, idx):
        local_cell = idx // self.n_genes
        gene = idx % self.n_genes
        original_cell = int(self.cell_indices[local_cell])
        original_idx = original_cell * self.n_genes + gene
        return self.base_dataset[original_idx]

# ==================== 2. 多组学编码器（支持适配层） ====================
class SimpleMultiOmicsEncoder(nn.Module):
    def __init__(self, modal_dims, latent_dim=64, hidden_dims=[2048,512]):
        super().__init__()
        self.modal_dims = modal_dims
        self.latent_dim = latent_dim
        # 显式创建编码器和解码器
        self.encoder_gex = self._build_encoder(modal_dims[0], hidden_dims, latent_dim)
        self.encoder_methy = self._build_encoder(modal_dims[1], hidden_dims, latent_dim)
        self.encoder_mut = self._build_encoder(modal_dims[2], hidden_dims, latent_dim)
        self.encoder_cna = self._build_encoder(modal_dims[3], hidden_dims, latent_dim)
        self.decoder_gex = self._build_decoder(latent_dim, modal_dims[0], hidden_dims)
        self.decoder_methy = self._build_decoder(latent_dim, modal_dims[1], hidden_dims)
        self.decoder_mut = self._build_decoder(latent_dim, modal_dims[2], hidden_dims)
        self.decoder_cna = self._build_decoder(latent_dim, modal_dims[3], hidden_dims)
        self.encoders = [self.encoder_gex, self.encoder_methy, self.encoder_mut, self.encoder_cna]
        self.decoders = [self.decoder_gex, self.decoder_methy, self.decoder_mut, self.decoder_cna]
        # 适配层：用于将 DepMap 中维度不匹配的模态映射到预训练期望的维度
        self.adapters = nn.ModuleList([None, None, None, None])

    def _build_encoder(self, input_dim, hidden_dims, latent_dim):
        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, latent_dim))
        layers.append(nn.BatchNorm1d(latent_dim))
        return nn.Sequential(*layers)

    def _build_decoder(self, latent_dim, output_dim, hidden_dims):
        layers = []
        for h in reversed(hidden_dims):
            layers.append(nn.Linear(latent_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            latent_dim = h
        layers.append(nn.Linear(latent_dim, output_dim))
        return nn.Sequential(*layers)

    def add_adapter(self, modal_idx, input_dim, target_dim):
        """添加一个线性层，将输入维度 input_dim 映射到 target_dim"""
        adapter = nn.Linear(input_dim, target_dim)
        self.adapters[modal_idx] = adapter
        self.add_module(f'adapter_{modal_idx}', adapter)

    def forward(self, input_x, use_adapters=False):
        recons = []
        latents = []
        for i, (x, enc, dec) in enumerate(zip(input_x, self.encoders, self.decoders)):
            if use_adapters and self.adapters[i] is not None:
                x = self.adapters[i](x)
            z = enc(x)
            recon = dec(z)
            recons.append(recon)
            latents.append(z)
        return recons, latents

    def get_embedding(self, input_x, use_adapters=False):
        latents = []
        for i, (x, enc) in enumerate(zip(input_x, self.encoders)):
            if use_adapters and self.adapters[i] is not None:
                x = self.adapters[i](x)
            z = enc(x)
            latents.append(z)
        return torch.cat(latents, dim=1)

# ==================== 3. 依赖预测模型 ====================
class DependencyPredictor(nn.Module):
    def __init__(self, feature_extractor, fingerprint_tensor, use_adapters=False):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.use_adapters = use_adapters
        self.register_buffer('fingerprints', fingerprint_tensor)
        feat_dim = feature_extractor.latent_dim * len(feature_extractor.modal_dims)
        self.regressor = nn.Sequential(
            nn.Linear(feat_dim + fingerprint_tensor.size(1), 256),
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, input_x, gene_idx):
        sample_emb = self.feature_extractor.get_embedding(input_x, use_adapters=self.use_adapters)
        fp = self.fingerprints[gene_idx]
        return self.regressor(torch.cat([sample_emb, fp], dim=1)).squeeze()

# ==================== 4. 训练函数 ====================
def pretrain_model(model, dataloader, epochs, lr, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            input_x = [x.to(device) for x in batch]
            recons, _ = model(input_x, use_adapters=False)
            loss = sum(F.mse_loss(recons[i], input_x[i]) for i in range(len(input_x)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 10 == 0:
            print(f"Pretrain Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

def train_dependency(model, train_loader, val_loader, epochs, lr, device):
    # 只优化 requires_grad=True 的参数，确保适配层和回归头都能被训练
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError('No trainable parameters found.')
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    criterion = nn.MSELoss()
    best_val = float('inf')
    best_state = None
    for epoch in range(epochs):
        model.train()
        # 编码器参数被冻结时，同时固定其 BatchNorm 运行统计；适配层仍可反向传播。
        model.feature_extractor.eval()
        train_loss = 0
        for omics_dict, dep_score, gene_idx in train_loader:
            input_x = [omics_dict['gex'].to(device), omics_dict['methy'].to(device),
                       omics_dict['mut'].to(device), omics_dict['cna'].to(device)]
            dep_score = dep_score.to(device)
            gene_idx = gene_idx.to(device).long()
            pred = model(input_x, gene_idx)
            loss = criterion(pred, dep_score)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        avg_train = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for omics_dict, dep_score, gene_idx in val_loader:
                input_x = [omics_dict['gex'].to(device), omics_dict['methy'].to(device),
                           omics_dict['mut'].to(device), omics_dict['cna'].to(device)]
                dep_score = dep_score.to(device)
                gene_idx = gene_idx.to(device).long()
                pred = model(input_x, gene_idx)
                val_loss += criterion(pred, dep_score).item()
        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch+1}: Train Loss {avg_train:.4f}, Val Loss {avg_val:.4f}")
        if avg_val < best_val:
            best_val = avg_val
            # 必须深拷贝；浅拷贝可能继续引用随后被更新的张量
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model

def safe_pearson(x, y, min_samples=3):
    """计算 Pearson 相关；样本不足、含非有限值或任一输入为常数时返回 None。"""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < min_samples:
        return None
    if np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return None
    r, _ = pearsonr(x, y)
    return float(r) if np.isfinite(r) else None


def evaluate(model, val_loader, device):
    model.eval()
    preds, labels, gene_ids = [], [], []
    with torch.no_grad():
        for omics_dict, dep_score, gene_idx in val_loader:
            input_x = [omics_dict['gex'].to(device), omics_dict['methy'].to(device),
                       omics_dict['mut'].to(device), omics_dict['cna'].to(device)]
            dep_score = dep_score.to(device)
            gene_idx = gene_idx.to(device).long()
            pred = model(input_x, gene_idx)
            preds.append(pred.detach().cpu().numpy())
            labels.append(dep_score.detach().cpu().numpy())
            gene_ids.append(gene_idx.detach().cpu().numpy())

    preds = np.concatenate(preds).astype(np.float64, copy=False)
    labels = np.concatenate(labels).astype(np.float64, copy=False)
    gene_ids = np.concatenate(gene_ids)

    overall_rho = safe_pearson(labels, preds)
    if overall_rho is None:
        overall_rho = float('nan')

    per_gene = []
    skipped_genes = 0
    for g in np.unique(gene_ids):
        mask = gene_ids == g
        r = safe_pearson(labels[mask], preds[mask])
        if r is None:
            skipped_genes += 1
        else:
            per_gene.append(r)

    avg_gene = float(np.mean(per_gene)) if per_gene else float('nan')
    print(f"Per-gene Pearson: {len(per_gene)} valid genes, {skipped_genes} skipped genes")
    return float(overall_rho), avg_gene, preds, labels, gene_ids

# ==================== 5. 主程序 ====================
if __name__ == '__main__':
    random.seed(66)
    np.random.seed(66)
    torch.manual_seed(66)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    # ========== 修改为你的实际路径 ==========
    TCGA_GEX = '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Expression_230109.csv'
    TCGA_METHY = '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv'
    TCGA_MUT = '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Mutation_230109.csv'
    TCGA_CNA = '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv'
    SAMPLE_LIST = None
    DEPMAP_OMICS_DIR = '../dataset/omics/'
    DEPMAP_DEPENDENCY = '../dataset/dependency.csv'
    FINGERPRINT_FILE = '../data/cgp_fingerprint.npy'
    OUT_DIR = '../result'
    os.makedirs(OUT_DIR, exist_ok=True)

    # TCGA 维度（预训练使用）
    TCGA_MODAL_DIMS = [6016, 6617, 4539, 7460]
    LATENT_DIM = 64
    HIDDEN_DIMS = [2048, 512]
    BATCH_SIZE = 64
    PRETRAIN_EPOCHS = 30
    DEP_EPOCHS = 30
    LR_PRETRAIN = 1e-4
    LR_DEP = 1e-3

    # 1. 加载 TCGA 数据并预训练
    print("Loading TCGA data...")
    tcga_dataset = TCGA_Dataset(TCGA_GEX, TCGA_METHY, TCGA_MUT, TCGA_CNA, SAMPLE_LIST)
    tcga_loader = DataLoader(tcga_dataset, batch_size=BATCH_SIZE, shuffle=True)

    print("Pretraining multi-omics encoder on TCGA...")
    model = SimpleMultiOmicsEncoder(TCGA_MODAL_DIMS, LATENT_DIM, HIDDEN_DIMS).to(device)
    pretrain_model(model, tcga_loader, PRETRAIN_EPOCHS, LR_PRETRAIN, device)

    # 2. 加载 DepMap 数据，获取实际维度
    print("Loading DepMap data...")
    dep_dataset = DepMap_Dataset(DEPMAP_OMICS_DIR, DEPMAP_DEPENDENCY)
    depmap_dims = []
    for i, key in enumerate(['gex','methy','mut','cna']):
        dim = dep_dataset.omics[key].shape[1]
        depmap_dims.append(dim)
        print(f"DepMap {key} dimension: {dim}")
    # 为不匹配的模态添加适配层
    adapt_needed = False
    for i, (tcga_dim, dep_dim) in enumerate(zip(TCGA_MODAL_DIMS, depmap_dims)):
        if tcga_dim != dep_dim:
            print(f"Dimension mismatch for modal {i}: TCGA {tcga_dim} vs DepMap {dep_dim}. Adding adapter.")
            model.add_adapter(i, dep_dim, tcga_dim)
            adapt_needed = True
    # 冻结编码器参数，但适配层需要训练
    for param in model.parameters():
        param.requires_grad = False
    if adapt_needed:
        for adapter in model.adapters:
            if adapter is not None:
                for param in adapter.parameters():
                    param.requires_grad = True

    # 按细胞系切分，而不是随机切分 cell-gene 配对，避免同一细胞系泄漏到验证集。
    rng = np.random.default_rng(66)
    all_cells = np.arange(dep_dataset.n_cells)
    rng.shuffle(all_cells)
    n_train_cells = max(1, int(0.8 * dep_dataset.n_cells))
    train_cells = all_cells[:n_train_cells]
    val_cells = all_cells[n_train_cells:]
    if len(val_cells) == 0:
        raise RuntimeError('Validation split is empty; at least two cell lines are required.')

    train_sub = CellGeneSubset(dep_dataset, train_cells)
    val_sub = CellGeneSubset(dep_dataset, val_cells)
    print(f"Cell-level split: {len(train_cells)} train cells, {len(val_cells)} validation cells")
    train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_sub, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 基因指纹
    genes = dep_dataset.genes
    if os.path.exists(FINGERPRINT_FILE):
        fp = np.load(FINGERPRINT_FILE)
        if fp.shape[0] != len(genes):
            fp = fp[:len(genes)]
        fingerprint = torch.from_numpy(fp).float().to(device)
        print("Fingerprint loaded.")
    else:
        print("Fingerprint not found, using random.")
        fingerprint = torch.randn(len(genes), 3115).to(device)

    # 4. 构建依赖预测器（使用适配层）
    dep_predictor = DependencyPredictor(model, fingerprint, use_adapters=adapt_needed).to(device)
    # 冻结特征提取器（适配层除外）
    for param in dep_predictor.feature_extractor.parameters():
        param.requires_grad = False
    if adapt_needed:
        for adapter in dep_predictor.feature_extractor.adapters:
            if adapter is not None:
                for param in adapter.parameters():
                    param.requires_grad = True

    # 5. 训练依赖预测头
    print("Training dependency predictor...")
    dep_predictor = train_dependency(dep_predictor, train_loader, val_loader,
                                     DEP_EPOCHS, LR_DEP, device)

    # 6. 评估
    overall_rho, avg_gene_rho, preds, labels, gene_idx = evaluate(dep_predictor, val_loader, device)
    print(f"Overall Pearson ρ: {overall_rho:.4f}" if np.isfinite(overall_rho) else "Overall Pearson ρ: undefined")
    print(f"Average per-gene ρ: {avg_gene_rho:.4f}" if np.isfinite(avg_gene_rho) else "Average per-gene ρ: undefined")

    # 7. 保存结果
    torch.save(dep_predictor.state_dict(), os.path.join(OUT_DIR, 'deepdep_model.pt'))
    np.savez(os.path.join(OUT_DIR, 'predictions.npz'),
             predictions=preds, true_labels=labels, gene_indices=gene_idx)
    metrics = {
        'overall_pearson': float(overall_rho) if np.isfinite(overall_rho) else None,
        'avg_per_gene_pearson': float(avg_gene_rho) if np.isfinite(avg_gene_rho) else None,
    }
    with open(os.path.join(OUT_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("Done. Results saved to", OUT_DIR)
