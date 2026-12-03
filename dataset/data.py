#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
preprocess_tcga_depmap.py

功能：
1. 从 TCGA 表达矩阵中提取基因列表（清理基因名，去除 exp_ 前缀，去重，可选方差筛选）。
2. 从 TCGA 获取甲基化探针列表、CNV 片段列表、有害突变基因列表。
3. 将 DepMap 原始数据（表达、甲基化、突变、CNV、依赖）对齐到这些 TCGA 特征列表。
4. 强制样本对齐：取所有模态样本交集，统一行顺序，缺失填充 0。
5. 输出对齐后的文件到 omics/ 目录。
"""

import os
import re
import pandas as pd
import numpy as np
from tqdm import tqdm

# ========== 配置参数 (请根据实际路径修改) ==========
# TCGA 相关路径
TCGA_EXPR_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Expression_230109.csv"
TCGA_METH_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv"
TCGA_MUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Mutation_230109.csv"
TCGA_CNV_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv"

# DepMap 原始数据路径（根据实际下载的文件名修改）
DEPMAP_EXPR_FILE = "../TCGA_PanCancer_Dataset/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
DEPMAP_METH_FILE = "../TCGA_PanCancer_Dataset/Methylation_(1kb_upstream_TSS)_subsetted_NAsdropped.csv"
DEPMAP_MUT_FILE = "../TCGA_PanCancer_Dataset/OmicsSomaticMutations.csv"
DEPMAP_CNV_FILE = "../TCGA_PanCancer_Dataset/OmicsCNGene.csv"
DEPMAP_DEP_FILE = "../TCGA_PanCancer_Dataset/CRISPRGeneEffect.csv"

# 输出目录
OUTPUT_DIR = "omics"
# 输出特征列表的目录（通常与 TCGA 数据同目录）
FEATURE_OUTPUT_DIR = "../TCGA_PanCancer_Dataset"

# 是否对 TCGA 基因进行方差筛选（与预训练一致）
FILTER_BY_VARIANCE = True   # 设为 False 可保留全部去重后的基因
VARIANCE_THRESHOLD = 1.0

# ========== 辅助函数 ==========
def extract_gene_symbol(gene_str: str) -> str:
    """
    从各种格式中提取纯基因名：
    - 'exp_A1BG' → 'A1BG'
    - 'exp A1BG' → 'A1BG'
    - 'TSPAN6 (7105)' → 'TSPAN6'
    - 'ENSG00000139618 (BRCA1)' → 'BRCA1'
    """
    if pd.isna(gene_str):
        return None
    s = str(gene_str).strip()
    # 去除 'exp ' 或 'exp_' 前缀（TCGA 特有）
    if s.startswith('exp '):
        s = s[4:]
    elif s.startswith('exp_'):
        s = s[4:]
    # 优先提取括号内的内容（Gene Symbol）
    match = re.search(r'\(([A-Za-z0-9\-]+)\)', s)
    if match:
        return match.group(1)
    # 否则匹配括号/空格之前的部分
    match = re.match(r'^([A-Za-z0-9\-]+)', s)
    if match:
        return match.group(1)
    return s

def load_tcga_gene_list(expr_file, filter_by_variance=False, variance_thresh=1.0):
    """
    从 TCGA 表达矩阵提取基因列表，自动清理列名并去重。
    返回去重后的基因名列表（顺序按文件中首次出现）。
    """
    print("Loading TCGA expression data...")
    df = pd.read_csv(expr_file, index_col=0)
    # 清理列名
    clean_cols = [extract_gene_symbol(c) for c in df.columns]
    df.columns = clean_cols
    # 删除重复列（保留第一次出现）
    df = df.loc[:, ~df.columns.duplicated(keep='first')]

    if filter_by_variance:
        print("Filtering genes by variance...")
        gene_std = df.std(axis=0)
        selected = gene_std[gene_std > variance_thresh].index.tolist()
        print(f"Original genes: {len(gene_std)}, after variance filter: {len(selected)}")
        return selected
    else:
        genes = list(df.columns)
        print(f"Total unique genes from TCGA: {len(genes)}")
        return genes

def load_tcga_feature_list(file_path, feature_type):
    """读取 TCGA 的甲基化探针/CNV 片段列表（从列名提取，无需去重）"""
    print(f"Loading TCGA {feature_type} features...")
    df = pd.read_csv(file_path, index_col=0)
    features = list(df.columns)
    print(f"Number of {feature_type} features: {len(features)}")
    return features


def load_tcga_mutation_genes(mut_file):
    """
    从 TCGA 突变宽矩阵文件中提取基因列表。
    文件格式：第一列为样本ID（列名 "ID"），其余列名格式为 "mut_GENE"。
    返回所有去重后的基因名列表（按列顺序）。
    """
    print("Loading TCGA mutation wide-format file to extract gene list...")
    # 只读取列名，不加载全部数据（避免内存过大）
    df_cols = pd.read_csv(mut_file, nrows=0)
    # 获取所有列名
    all_cols = df_cols.columns.tolist()
    # 第一列是 ID，跳过
    gene_cols = [col for col in all_cols if col.startswith('mut_')]

    # 提取基因名：去掉 'mut_' 前缀，并清理可能的后续乱码（如 mut_ABCA1mut_ABCA1...）
    gene_names = []
    for col in gene_cols:
        # 去掉 'mut_' 前缀
        gene = col[4:]
        # 如果基因名中包含多个基因（如 ABCA1mut_ABCA1），只取第一个基因名
        # 使用正则提取字母数字部分（第一个连续片段）
        match = re.match(r'^([A-Za-z0-9]+)', gene)
        if match:
            gene = match.group(1)
        # 跳过明显的无效名称（如空字符串或非基因名）
        if gene and len(gene) > 0:
            gene_names.append(gene)
        else:
            print(f"Warning: skipped invalid column name: {col}")

    # 去重并保持顺序
    unique_genes = []
    seen = set()
    for g in gene_names:
        if g not in seen:
            seen.add(g)
            unique_genes.append(g)

    print(f"Extracted {len(unique_genes)} unique genes from mutation file (total mutation columns: {len(gene_cols)})")
    return unique_genes

def save_list_to_file(lst, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        for item in lst:
            f.write(f"{item}\n")
    print(f"Saved to {output_path}")

# ========== DepMap 数据对齐转换（返回 DataFrame，不保存） ==========
def align_expression(expr_file, target_genes):
    """DepMap 表达数据：清理列名，对齐到 target_genes 顺序，返回 DataFrame（行=样本，列=基因）"""
    print("Processing DepMap expression...")
    df = pd.read_csv(expr_file, low_memory=False)
    # 识别基因列：列名包含括号的列（或者取第5列之后）
    gene_columns = [col for col in df.columns if '(' in col and ')' in col]
    if not gene_columns:
        gene_columns = df.columns[5:].tolist()
    print(f"Found {len(gene_columns)} gene columns")
    # 清理基因名
    clean_gene_names = [col.split('(')[0].strip() for col in gene_columns]
    # 样本列
    sample_col = 'ModelID' if 'ModelID' in df.columns else 'DepMap_ID'
    if sample_col not in df.columns:
        raise KeyError(f"Sample column '{sample_col}' not found.")
    # 去重（保留每个 ModelID 的第一行）
    df_unique = df.drop_duplicates(subset=sample_col, keep='first')
    df_expr = df_unique.set_index(sample_col)[gene_columns]
    df_expr.columns = clean_gene_names
    # 对齐目标基因
    common = [g for g in target_genes if g in df_expr.columns]
    print(f"Expression: matched {len(common)}/{len(target_genes)} genes")
    df_aligned = df_expr[common].reindex(columns=target_genes, fill_value=0)
    df_aligned = df_aligned.fillna(0).astype(np.float32)
    print(f"Expression shape before sample alignment: {df_aligned.shape}")
    return df_aligned

def align_methylation(meth_file, target_features):
    """DepMap 甲基化数据：对齐到 TCGA 甲基化特征列表，返回 DataFrame"""
    print("Processing DepMap methylation...")
    df = pd.read_csv(meth_file, low_memory=False)
    sample_col = df.columns[0]
    probe_columns = list(df.columns[1:])
    # 清理探针名（可能包含下划线等，直接取原样或提取基因名）
    clean_probes = [extract_gene_symbol(p) for p in probe_columns]
    df_probes = df.set_index(sample_col)[probe_columns]
    df_probes.columns = clean_probes
    common = [f for f in target_features if f in df_probes.columns]
    print(f"Methylation: matched {len(common)}/{len(target_features)} features")
    df_aligned = df_probes[common].reindex(columns=target_features, fill_value=0)
    df_aligned = df_aligned.fillna(0).astype(np.float32)
    print(f"Methylation shape before sample alignment: {df_aligned.shape}")
    return df_aligned

def align_cnv(cnv_file, target_features):
    """DepMap CNV 数据：对齐到 TCGA CNV 特征列表，返回 DataFrame"""
    print("Processing DepMap CNV...")
    df = pd.read_csv(cnv_file, low_memory=False)
    # 识别基因列（列名包含括号）
    gene_columns = [col for col in df.columns if '(' in col and ')' in col]
    if not gene_columns:
        gene_columns = df.columns[5:].tolist()
    print(f"Found {len(gene_columns)} CNV gene columns")
    clean_genes = [col.split('(')[0].strip() for col in gene_columns]
    sample_col = 'ModelID' if 'ModelID' in df.columns else 'DepMap_ID'
    if sample_col not in df.columns:
        raise KeyError(f"Sample column '{sample_col}' not found.")
    df_unique = df.drop_duplicates(subset=sample_col, keep='first')
    df_cnv = df_unique.set_index(sample_col)[gene_columns]
    df_cnv.columns = clean_genes
    common = [f for f in target_features if f in df_cnv.columns]
    print(f"CNV: matched {len(common)}/{len(target_features)} features")
    df_aligned = df_cnv[common].reindex(columns=target_features, fill_value=0)
    df_aligned = df_aligned.fillna(0).astype(np.float32)
    print(f"CNV shape before sample alignment: {df_aligned.shape}")
    return df_aligned

def align_mutation(mut_file, target_genes):
    """
    突变数据：构建二元矩阵，对齐到目标基因列表。
    注意：此处 target_genes 应为有害突变基因列表（如从 TCGA 提取的）。
    """
    print("Processing DepMap mutation...")
    mut_df = pd.read_csv(mut_file, low_memory=False)
    # 筛选有害突变（与 TCGA 保持一致）
    if 'isDeleterious' in mut_df.columns:
        mut_df = mut_df[mut_df['isDeleterious'] == True]
    elif 'Variant_Classification' in mut_df.columns:
        deleterious_types = ['Missense_Mutation', 'Nonsense_Mutation', 'Frame_Shift_Del',
                             'Frame_Shift_Ins', 'Splice_Site', 'Nonstop_Mutation']
        mut_df = mut_df[mut_df['Variant_Classification'].isin(deleterious_types)]
    sample_col = 'ModelID' if 'ModelID' in mut_df.columns else 'DepMap_ID'
    gene_col = 'HugoSymbol' if 'HugoSymbol' in mut_df.columns else 'Gene'
    if sample_col not in mut_df.columns:
        raise KeyError(f"Sample column '{sample_col}' not found in mutation file.")
    if gene_col not in mut_df.columns:
        raise KeyError(f"Gene column '{gene_col}' not found in mutation file.")
    # 使用所有出现突变的细胞系作为初始行（后续会强制对齐到公共集）
    all_cell_lines = mut_df[sample_col].unique()
    mut_mat = pd.DataFrame(0, index=all_cell_lines, columns=target_genes)
    for _, row in tqdm(mut_df.iterrows(), total=len(mut_df), desc="Building mutation matrix"):
        cell = row[sample_col]
        gene = row[gene_col]
        if gene in target_genes:
            mut_mat.loc[cell, gene] = 1
    mut_mat = mut_mat.reindex(columns=target_genes, fill_value=0).fillna(0).astype(np.float32)
    print(f"Mutation shape before sample alignment: {mut_mat.shape}")
    return mut_mat

def align_dependency(dep_file, target_genes):
    """CRISPR 依赖矩阵：清理列名，对齐到目标基因列表，返回 DataFrame"""
    print("Processing DepMap dependency...")
    df = pd.read_csv(dep_file, index_col=0)
    df.columns = [extract_gene_symbol(c) for c in df.columns]
    common = [g for g in target_genes if g in df.columns]
    print(f"Dependency: matched {len(common)}/{len(target_genes)} genes")
    df_aligned = df[common].reindex(columns=target_genes, fill_value=0)
    df_aligned = df_aligned.fillna(0).astype(np.float32)
    print(f"Dependency shape before sample alignment: {df_aligned.shape}")
    return df_aligned

# ========== 主程序 ==========
def main():
    # Step 1: 从 TCGA 提取基因列表（表达）
    print("=" * 60)
    print("Step 1: Extract gene list from TCGA expression matrix")
    print("=" * 60)
    tcga_genes = load_tcga_gene_list(TCGA_EXPR_FILE,
                                     filter_by_variance=FILTER_BY_VARIANCE,
                                     variance_thresh=VARIANCE_THRESHOLD)
    save_list_to_file(tcga_genes, os.path.join(FEATURE_OUTPUT_DIR, "gene_names.csv"))

    # Step 2: 从 TCGA 获取其他特征列表（甲基化探针、CNV 片段、有害突变基因）
    print("\n" + "=" * 60)
    print("Step 2: Extract other feature lists from TCGA")
    print("=" * 60)
    tcga_meth_features = load_tcga_feature_list(TCGA_METH_FILE, "methylation")
    save_list_to_file(tcga_meth_features, os.path.join(FEATURE_OUTPUT_DIR, "tcga_meth_features.txt"))

    tcga_cnv_features = load_tcga_feature_list(TCGA_CNV_FILE, "CNV")
    save_list_to_file(tcga_cnv_features, os.path.join(FEATURE_OUTPUT_DIR, "tcga_cnv_features.txt"))

    tcga_mut_genes = load_tcga_mutation_genes(TCGA_MUT_FILE)
    save_list_to_file(tcga_mut_genes, os.path.join(FEATURE_OUTPUT_DIR, "tcga_mut_genes.txt"))

    # Step 3: 读取 DepMap 各模态数据（返回 DataFrame，尚未统一样本）
    print("\n" + "=" * 60)
    print("Step 3: Load and align DepMap data to TCGA features")
    print("=" * 60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 表达（目标：全部表达基因）
    df_expr = align_expression(DEPMAP_EXPR_FILE, tcga_genes)
    # 甲基化（目标：TCGA 甲基化探针）
    df_meth = align_methylation(DEPMAP_METH_FILE, tcga_meth_features)
    # CNV（目标：TCGA CNV 片段列表；注意 DepMap 为基因水平，匹配数可能为 0）
    df_cnv = align_cnv(DEPMAP_CNV_FILE, tcga_cnv_features)
    # 突变（目标：TCGA 有害突变基因列表）
    df_mut = align_mutation(DEPMAP_MUT_FILE, tcga_mut_genes)
    # 依赖（目标：全部表达基因，也可使用有害突变基因，此处使用全部基因）
    df_dep = align_dependency(DEPMAP_DEP_FILE, tcga_genes)

    # Step 4: 强制性样本对齐 —— 取所有模态样本索引的交集
    print("\n" + "=" * 60)
    print("Step 4: Force sample alignment across all modalities")
    print("=" * 60)
    sample_sets = [set(df_expr.index), set(df_meth.index), set(df_cnv.index),
                   set(df_mut.index), set(df_dep.index)]
    common_samples = sorted(list(set.intersection(*sample_sets)))
    print(f"Expression samples: {len(df_expr.index)}")
    print(f"Methylation samples: {len(df_meth.index)}")
    print(f"CNV samples: {len(df_cnv.index)}")
    print(f"Mutation samples: {len(df_mut.index)}")
    print(f"Dependency samples: {len(df_dep.index)}")
    print(f"Common samples after intersection: {len(common_samples)}")

    if len(common_samples) == 0:
        raise RuntimeError("No common samples found across all modalities. Check your data.")

    # 重新索引到公共样本顺序，缺失值填充 0
    df_expr = df_expr.reindex(common_samples, fill_value=0)
    df_meth = df_meth.reindex(common_samples, fill_value=0)
    df_cnv = df_cnv.reindex(common_samples, fill_value=0)
    df_mut = df_mut.reindex(common_samples, fill_value=0)
    df_dep = df_dep.reindex(common_samples, fill_value=0)

    # Step 5: 保存对齐后的文件
    print("\n" + "=" * 60)
    print("Step 5: Saving aligned omics files")
    print("=" * 60)
    df_expr.to_csv(os.path.join(OUTPUT_DIR, "expression.csv"))
    df_meth.to_csv(os.path.join(OUTPUT_DIR, "methylation.csv"))
    df_cnv.to_csv(os.path.join(OUTPUT_DIR, "cnv.csv"))
    df_mut.to_csv(os.path.join(OUTPUT_DIR, "mutation.csv"))
    df_dep.to_csv(os.path.join(OUTPUT_DIR, "dependency.csv"))

    print(f"\nAll done. Aligned files saved in '{OUTPUT_DIR}' directory.")
    print(f"Each file has {len(common_samples)} rows (samples) and the same sample order.")
    print("\nFeature dimensions:")
    print(f"  Expression: {df_expr.shape[1]} (target: {len(tcga_genes)})")
    print(f"  Methylation: {df_meth.shape[1]} (target: {len(tcga_meth_features)})")
    print(f"  CNV: {df_cnv.shape[1]} (target: {len(tcga_cnv_features)})")
    print(f"  Mutation: {df_mut.shape[1]} (target: {len(tcga_mut_genes)})")
    print(f"  Dependency: {df_dep.shape[1]} (target: {len(tcga_genes)})")

if __name__ == "__main__":
    main()