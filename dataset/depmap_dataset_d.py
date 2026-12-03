import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os


def extract_gene_symbol(gene_str):
    """从 'TSPAN6 (7105)' 提取 'TSPAN6'"""
    if pd.isna(gene_str):
        return None
    s = str(gene_str).strip()
    if '(' in s:
        return s.split('(')[0].strip()
    return s


class DepMapDataset(Dataset):
    def __init__(self, omics_dir, gene_effect_file, gene_fingerprints_npy=None, limit_pair_num=None):
        """
        omics_dir: directory containing expression.csv, methylation.csv, mutation.csv, cnv.csv, dependency.csv
        gene_effect_file: ignored if dependency.csv already exists, kept for compatibility
        gene_fingerprints_npy: path to .npy file of shape (num_genes, fingerprint_dim)
        limit_pair_num: if not None, only use the first limit_pair_num sample-gene pairs (for debugging)
        """
        # 1. 读取各组学数据（这些文件应该已经由 preprocess_tcga_depmap.py 对齐）
        self.expr = pd.read_csv(os.path.join(omics_dir, "expression.csv"), index_col=0)
        self.meth = pd.read_csv(os.path.join(omics_dir, "methylation.csv"), index_col=0)
        self.mut = pd.read_csv(os.path.join(omics_dir, "mutation.csv"), index_col=0)
        self.cnv = pd.read_csv(os.path.join(omics_dir, "cnv.csv"), index_col=0)
        self.dep = pd.read_csv(os.path.join(omics_dir, "dependency.csv"), index_col=0)

        # 2. 确保样本交集
        common_samples = set(self.expr.index) & set(self.meth.index) & set(self.mut.index) & set(self.cnv.index) & set(
            self.dep.index)
        self.samples = sorted(list(common_samples))
        print(f"Number of common samples: {len(self.samples)}")

        # 3. 基因列表（来自依赖矩阵的列，已对齐）
        self.genes = list(self.dep.columns)
        print(f"Number of genes: {len(self.genes)}")

        # 4. 预先提取数值数组（样本 × 基因）
        self.expr_arr = self.expr.loc[self.samples, self.genes].values.astype(np.float32)
        self.meth_arr = self.meth.loc[self.samples, self.genes].values.astype(np.float32)
        self.mut_arr = self.mut.loc[self.samples, self.genes].values.astype(np.float32)
        self.cnv_arr = self.cnv.loc[self.samples, self.genes].values.astype(np.float32)
        self.dep_arr = self.dep.loc[self.samples, self.genes].values.astype(np.float32)

        # 5. 构建样本-基因对列表（用于快速索引限制）
        self.pair_list = [(s_idx, g_idx) for s_idx in range(len(self.samples)) for g_idx in range(len(self.genes))]
        if limit_pair_num is not None and limit_pair_num < len(self.pair_list):
            self.pair_list = self.pair_list[:limit_pair_num]
        print(f"Total sample-gene pairs: {len(self.pair_list)}")

        # 6. 基因指纹
        if gene_fingerprints_npy is not None and os.path.exists(gene_fingerprints_npy):
            fingerprints = np.load(gene_fingerprints_npy).astype(np.float32)
            # 确保与 self.genes 顺序一致
            # 这里假设 saved fingerprints 的行顺序与 self.genes 完全一致（由构建脚本保证）
            self.gene_fingerprints = torch.from_numpy(fingerprints)
        else:
            # 占位符：使用单位矩阵（每个基因独热编码）
            print("Warning: gene_fingerprints.npy not found, using identity matrix as placeholder.")
            self.gene_fingerprints = torch.eye(len(self.genes), dtype=torch.float32)
        print("expr shape:", self.expr.shape)  # 在 DepMapDataset 初始化后
        print("self.genes length:", len(self.genes))
        print("依赖矩阵列数:", self.dep.shape[1])
        # 如果需要，可以预先提取所有指纹张量（但已作为张量存储）

    def __len__(self):
        return len(self.pair_list)

    def __getitem__(self, idx):
        s_idx, g_idx = self.pair_list[idx]
        # 提取组学数据（每个特征向量形状 (n_genes,)）
        gex = torch.from_numpy(self.expr_arr[s_idx, :].copy()).float()
        meth = torch.from_numpy(self.meth_arr[s_idx, :].copy()).float()
        mut = torch.from_numpy(self.mut_arr[s_idx, :].copy()).float()
        cna = torch.from_numpy(self.cnv_arr[s_idx, :].copy()).float()
        label = torch.tensor(self.dep_arr[s_idx, g_idx], dtype=torch.float32)
        fingerprint = self.gene_fingerprints[g_idx]  # (fingerprint_dim,)

        omics = {'gex': gex, 'methy': meth, 'mut': mut, 'cna': cna}
        return omics, label, fingerprint

    def align_dependency(dep_file, target_genes, output_file):
        """处理 CRISPR 依赖矩阵，清理列名并对齐到 target_genes"""
        print("Processing DepMap dependency (CRISPR Gene Effect)...")
        df = pd.read_csv(dep_file, index_col=0)
        # 清理列名（提取纯基因符号）
        df.columns = [extract_gene_symbol(c) for c in df.columns]
        # 对齐目标基因
        common = [g for g in target_genes if g in df.columns]
        print(f"Dependency: matched {len(common)}/{len(target_genes)} genes")
        df_aligned = df[common].reindex(columns=target_genes, fill_value=0).astype(np.float32)
        df_aligned = df_aligned.fillna(0).astype(np.float32)
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df_aligned.to_csv(output_file)
        print(f"Saved to {output_file}, shape {df_aligned.shape}")