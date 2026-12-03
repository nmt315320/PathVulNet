#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
preprocess_tcga_depmap.py (简化版)

功能：
1. 从 TCGA 表达矩阵提取基因列表（清理基因名，去重，可选方差筛选）
2. 从 TCGA 甲基化文件提取探针列表
3. 从 TCGA CNV 文件提取片段列表（如 1p36.33）
输出文件保存到指定目录，用于后续数据对齐。
"""
import pandas as pd
import os
import re
import pandas as pd

# ========== 配置参数（请根据实际路径修改）==========
TCGA_EXPR_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Expression_230109.csv"
TCGA_METH_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv"
TCGA_CNV_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv"
TCGA_MUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Mutation_230109.csv"
# 输出文件路径
OUTPUT_GENE_CSV = "../TCGA_PanCancer_Dataset/gene_names.csv"
OUTPUT_METH_TXT = "../TCGA_PanCancer_Dataset/tcga_meth_features.txt"
OUTPUT_CNV_TXT = "../TCGA_PanCancer_Dataset/tcga_cnv_features.txt"
OUTPUT_MUT_TXT = "../TCGA_PanCancer_Dataset/tcga_mut_genes.txt"
# 是否对基因进行方差筛选（False 则保留所有去重后的基因）
FILTER_BY_VARIANCE = False
VARIANCE_THRESHOLD = 1.0

def align_dependency(dep_file, target_genes, output_file):
    """CRISPR 依赖矩阵：清理列名，对齐到目标基因列表"""
    print("Processing DepMap dependency...")
    df = pd.read_csv(dep_file, index_col=0)
    # 清理列名：提取纯基因符号
    df.columns = [extract_gene_symbol(c) for c in df.columns]
    # 对齐到目标基因
    common = [g for g in target_genes if g in df.columns]
    print(f"Dependency: matched {len(common)}/{len(target_genes)} genes")
    df_aligned = df[common].reindex(columns=target_genes, fill_value=0)
    df_aligned = df_aligned.fillna(0).astype(np.float32)
    df_aligned.to_csv(output_file)
    print(f"Saved to {output_file}, shape {df_aligned.shape}")
    return df_aligned
# ========== 辅助函数 ==========
# def extract_gene_symbol(gene_str: str) -> str:
#     """从 'TSPAN6 (7105)' 或 'exp A1BG' 或 'ENSG00000139618 (BRCA1)' 中提取纯基因名"""
#     if pd.isna(gene_str):
#         return None
#     s = str(gene_str).strip()
#     # 去除 'exp ' 前缀（TCGA 特有）
#     if s.startswith('exp_'):
#         s = s[4:]
#     # 优先提取括号内的内容（Gene Symbol）
#     match = re.search(r'\(([A-Za-z0-9\-]+)\)', s)
#     if match:
#         return match.group(1)
#     # 否则匹配括号/空格之前的部分
#     match = re.match(r'^([A-Za-z0-9\-]+)', s)
#     if match:
#         return match.group(1)
#     return s
def extract_gene_symbol(gene_str: str) -> str:
    """从 'exp_AC002398.12' 或 'TSPAN6 (7105)' 中提取纯基因名，保留所有原始字符"""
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
    # 否则直接返回处理后的字符串（不再用正则截取）
    return s

def load_tcga_gene_list(expr_file, filter_by_variance=False, variance_thresh=1.0):
    print("Loading TCGA expression data...")
    df_raw = pd.read_csv(expr_file, header=0, index_col=0)
    raw_columns = df_raw.columns.tolist()
    clean_genes = [extract_gene_symbol(c) for c in raw_columns]
    # 直接使用清理后的基因名（允许重复，但后面方差筛选时会自然处理）
    df_raw.columns = clean_genes
    # 不进行主动去重，让 pandas 处理重复列（但通常不应有重复）
    if filter_by_variance:
        gene_std = df_raw.std(axis=0)
        selected = gene_std[gene_std > variance_thresh].index.tolist()
        print(f"Original genes: {len(gene_std)}, after variance filter: {len(selected)}")
        return selected
    else:
        genes = list(df_raw.columns)
        print(f"Total genes from TCGA: {len(genes)}")
        return genes


def load_tcga_feature_list(file_path, feature_type):
    """读取 TCGA 甲基化或 CNV 文件的列名（特征列表）"""
    print(f"Loading TCGA {feature_type} features...")
    df = pd.read_csv(file_path, index_col=0)
    features = list(df.columns)
    print(f"Number of {feature_type} features: {len(features)}")
    return features


def save_list_to_csv(lst, output_path, col_name="gene_symbol"):
    """将列表保存为单列 CSV"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame({col_name: lst})
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")


def save_list_to_txt(lst, output_path):
    """将列表保存为纯文本，每行一个"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        for item in lst:
            f.write(f"{item}\n")
    print(f"Saved to {output_path}")


def extract_mutation_genes_from_header(mut_file, output_csv, sample_id_column='ID'):
    """
    从突变文件的列名中提取基因名列表（假设文件为宽格式：第一列为样本ID，其余列为基因）。

    Parameters
    ----------
    mut_file : str
        TCGA 突变文件路径
    output_csv : str
        输出 CSV 路径
    sample_id_column : str
        样本ID列的名称，默认为 'ID'（可调整）
    """
    # 仅读取第一行（列名）
    header = pd.read_csv(mut_file, nrows=0).columns.tolist()

    # 找到样本ID列（通常是第一列，也可能名为 'ID' 或 'Sample' 等）
    # 若第一列名称完全匹配 sample_id_column，则跳过；否则跳过第一列
    if header[0] == sample_id_column:
        gene_columns = header[1:]
    else:
        # 假设第一列就是样本标识
        gene_columns = header[1:] if len(header) > 1 else []

    # 可选：清理基因名（去掉可能的前缀，如 "exp_"）
    cleaned_genes = []
    for g in gene_columns:
        if g.startswith('mut_'):
            g = g[4:]
        cleaned_genes.append(g)
    match = re.search(r'\(([^()]+)\)', g)
    if match:
        return match.group(1).strip()
    # 否则直接返回处理后的字符串（不再用正则截取）
    save_list_to_txt(cleaned_genes, OUTPUT_MUT_TXT)
    return g

    # 去重（保留顺序）
    # unique_genes = list(dict.fromkeys(cleaned_genes))
    #
    # # 保存为 CSV
    # out_df = pd.DataFrame(unique_genes, columns=['gene_symbol'])
    # out_df.to_csv(output_csv, index=False)
    # print(f"从突变文件列名中提取到 {len(unique_genes)} 个基因，已保存至 {output_csv}")
    # return unique_genes
# ========== 主程序 ==========
def main():
    print("=" * 60)
    print("Step 1: Extract gene list from TCGA expression matrix")
    print("=" * 60)
    # tcga_genes = load_tcga_gene_list(TCGA_EXPR_FILE,
    #                                  filter_by_variance=FILTER_BY_VARIANCE,
    #                                  variance_thresh=VARIANCE_THRESHOLD)
    # save_list_to_csv(tcga_genes, OUTPUT_GENE_CSV, col_name="gene_symbol")
    #
    # print("\n" + "=" * 60)
    # print("Step 2: Extract methylation probe list from TCGA")
    # print("=" * 60)
    # tcga_meth = load_tcga_feature_list(TCGA_METH_FILE, "methylation")
    # save_list_to_txt(tcga_meth, OUTPUT_METH_TXT)
    #
    # print("\n" + "=" * 60)
    # print("Step 3: Extract CNV fragment list from TCGA")
    # print("=" * 60)
    # tcga_cnv = load_tcga_feature_list(TCGA_CNV_FILE, "CNV")
    # save_list_to_txt(tcga_cnv, OUTPUT_CNV_TXT)
    #
    # print("\nAll done. Standard feature files saved.")
    extract_mutation_genes_from_header(TCGA_MUT_FILE, OUTPUT_MUT_TXT)
if __name__ == "__main__":
    main()
    # target_genes_df = pd.read_csv("../TCGA_PanCancer_Dataset/gene_names.csv")
    # target_genes = target_genes_df['gene_symbol'].tolist()
    # print(f"目标基因数量: {len(target_genes)}")
    # dep_raw = pd.read_csv("../TCGA_PanCancer_Dataset/CRISPRGeneEffect.csv", index_col=0)
    #
    # # 清理列名
    # dep_raw.columns = [extract_gene_symbol(c) for c in dep_raw.columns]
    #
    # # # 对齐到目标基因列表（保留目标基因中存在的列，缺失列填 0）
    # # common_genes = [g for g in target_genes if g in dep_raw.columns]
    # # print(f"匹配基因数: {len(common_genes)} / {len(target_genes)}")
    # #
    # # dep_aligned = dep_raw[common_genes].reindex(columns=target_genes, fill_value=0)
    # # dep_aligned = dep_aligned.fillna(0).astype('float32')
    #
    # # 保存为 CSV（行=细胞系，列=基因）
    # dep_raw.to_csv("dependency.csv")
    # print(f"dependency.csv 已保存，形状: {dep_raw.shape}")