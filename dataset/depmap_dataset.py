import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
import re

# ---------- 辅助函数：基因名清洗（与 TCGA 预训练保持一致）----------
def extract_gene_symbol(gene_str: str) -> str:
    """从 'exp_AC002398.12' 或 'TSPAN6 (7105)' 中提取纯基因名"""
    if pd.isna(gene_str):
        return None
    s = str(gene_str).strip()
    # 去除 'exp ' 或 'exp_' 前缀
    if s.startswith('exp '):
        s = s[4:]
    if s.startswith('exp_'):
        s = s[4:]
    # 如果包含括号，提取括号内内容
    match = re.search(r'\(([^()]+)\)', s)
    if match:
        return match.group(1).strip()
    return s


class DepMapDataset(Dataset):
    def __init__(
        self,
        omics_dir,
        dependency_file,
        gene_fingerprints_npy=None,
        limit_pair_num=None,
        # ---------- 新增对齐参数 ----------
        tcga_gene_list=None,   # list of str, TCGA 基因名（顺序）
        tcga_meth_list=None,   # list of str, TCGA 甲基化探针 ID
        tcga_mut_list=None,    # list of str, TCGA 突变基因名
        tcga_cnv_list=None     # list of str, TCGA CNV 片段名
    ):
        # ========= 1. 加载原始 omics 数据 =========
        self.expr = pd.read_csv(os.path.join(omics_dir, "expression.csv"), index_col=0)
        self.meth = pd.read_csv(os.path.join(omics_dir, "methylation.csv"), index_col=0)
        self.mut = pd.read_csv(os.path.join(omics_dir, "mutation.csv"), index_col=0)
        self.cnv = pd.read_csv(os.path.join(omics_dir, "cnv.csv"), index_col=0)
        self.dep = pd.read_csv(dependency_file, index_col=0)
        # ========= 2. 清洗列名：提取干净基因符号 =========
        self.expr.columns = [extract_gene_symbol(c) for c in self.expr.columns]
        self.mut.columns = [extract_gene_symbol(c) for c in self.mut.columns]
        self.dep.columns = [extract_gene_symbol(c) for c in self.dep.columns]
        # ========= 3. 对齐到 TCGA 特征列表 =========
        if tcga_gene_list is not None:
            # 表达数据：只保留 TCGA 基因列表中的列，缺失填 0，并按 TCGA 顺序重排
            common_genes = [g for g in tcga_gene_list if g in self.expr.columns]
            if len(common_genes) != len(tcga_gene_list):
                print(f"Expression: matched {len(common_genes)}/{len(tcga_gene_list)} genes, missing filled with 0")
            self.expr = self.expr.reindex(columns=common_genes, fill_value=0)
            # 补充完全缺失的基因（不在 common_genes 中）
            for g in tcga_gene_list:
                if g not in self.expr.columns:
                    self.expr[g] = 0.0
            self.expr = self.expr[tcga_gene_list]  # 强制 TCGA 顺序
        else:
            print("Warning: tcga_gene_list not provided, expression may have mismatched features")

        if tcga_meth_list is not None:
            # 甲基化：探针对齐，缺失填 0
            common_meth = [p for p in tcga_meth_list if p in self.meth.columns]
            if len(common_meth) != len(tcga_meth_list):
                print(f"Methylation: matched {len(common_meth)}/{len(tcga_meth_list)} probes, missing filled with 0")
            self.meth = self.meth.reindex(columns=common_meth, fill_value=0)
            for p in tcga_meth_list:
                if p not in self.meth.columns:
                    self.meth[p] = 0.0
            self.meth = self.meth[tcga_meth_list]
        else:
            print("Warning: tcga_meth_list not provided, methylation may have mismatched probes")

        if tcga_mut_list is not None:
            # 突变：binary，缺失基因填 0
            common_mut = [g for g in tcga_mut_list if g in self.mut.columns]
            if len(common_mut) != len(tcga_mut_list):
                print(f"Mutation: matched {len(common_mut)}/{len(tcga_mut_list)} genes, missing filled with 0")
            self.mut = self.mut.reindex(columns=common_mut, fill_value=0)
            for g in tcga_mut_list:
                if g not in self.mut.columns:
                    self.mut[g] = 0
            self.mut = self.mut[tcga_mut_list]
        else:
            print("Warning: tcga_mut_list not provided, mutation may have mismatched genes")

        if tcga_cnv_list is not None:
            # CNV：片段对齐，缺失填 0
            common_cnv = [s for s in tcga_cnv_list if s in self.cnv.columns]
            if len(common_cnv) != len(tcga_cnv_list):
                print(f"CNV: matched {len(common_cnv)}/{len(tcga_cnv_list)} segments, missing filled with 0")
            self.cnv = self.cnv.reindex(columns=common_cnv, fill_value=0)
            for s in tcga_cnv_list:
                if s not in self.cnv.columns:
                    self.cnv[s] = 0.0
            self.cnv = self.cnv[tcga_cnv_list]
        else:
            print("Warning: tcga_cnv_list not provided, CNV may have mismatched segments")

        # ========= 4. 样本对齐（原逻辑不变）=========
        omics_samples = set(self.expr.index) & set(self.meth.index) & set(self.mut.index) & set(self.cnv.index)
        dep_samples = set(self.dep.index)
        common_samples = omics_samples & dep_samples
        if len(common_samples) == 0:
            print("Omics sample names (first 5):", list(omics_samples)[:5])
            print("Dep sample names (first 5):", list(dep_samples)[:5])
            raise ValueError("No common samples between omics and dependency data. Check index naming.")
        self.samples = sorted(list(common_samples))
        print(f"Common samples after full alignment: {len(self.samples)}")

        self.expr = self.expr.loc[self.samples]
        self.meth = self.meth.loc[self.samples]
        self.mut = self.mut.loc[self.samples]
        self.cnv = self.cnv.loc[self.samples]

        # ========= 5. 加载依赖数据 =========
        #self.dep = pd.read_csv(dependency_file, index_col=0)
        #self.dep = self.dep.loc[self.samples]  # 对齐样本

        # ========= 6. 转换为 numpy 数组 =========
        self.expr_arr = self.expr.values.astype(np.float32)
        self.meth_arr = self.meth.values.astype(np.float32)
        self.mut_arr = self.mut.values.astype(np.float32)
        self.cnv_arr = self.cnv.values.astype(np.float32)
        self.dep_arr = self.dep.values.astype(np.float32)

        self.dep_genes = list(self.dep.columns)
        print(f"Dependency genes: {len(self.dep_genes)}")

        # ========= 7. 构建 pair list =========
        self.pair_list = []
        for s_idx in range(len(self.samples)):
            for g_idx in range(len(self.dep_genes)):
                self.pair_list.append((s_idx, g_idx))
        if limit_pair_num is not None:
            self.pair_list = self.pair_list[:limit_pair_num]
        print(f"Total pairs: {len(self.pair_list)}")

        # ========= 8. 基因指纹 =========
        if gene_fingerprints_npy is not None:
            fp = np.load(gene_fingerprints_npy)
            self.gene_fingerprints = torch.tensor(fp, dtype=torch.float32)
        else:
            self.gene_fingerprints = torch.eye(len(self.dep_genes), dtype=torch.float32)

    def __len__(self):
        return len(self.pair_list)

    def __getitem__(self, idx):
        s_idx, g_idx = self.pair_list[idx]
        omics = {
            "gex": torch.tensor(self.expr_arr[s_idx], dtype=torch.float32),
            "methy": torch.tensor(self.meth_arr[s_idx], dtype=torch.float32),
            "mut": torch.tensor(self.mut_arr[s_idx], dtype=torch.float32),
            "cna": torch.tensor(self.cnv_arr[s_idx], dtype=torch.float32)
        }
        label = torch.tensor(self.dep_arr[s_idx, g_idx], dtype=torch.float32)
        fingerprint = self.gene_fingerprints[g_idx]   # 形状 [fingerprint_dim]
        return omics, label, fingerprint