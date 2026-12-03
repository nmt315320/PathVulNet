# #!/usr/bin/env python
# # -*- coding: utf-8 -*-
# """
# 将 TCGA 宽格式数据（样本行 × 特征列）对齐到 DeepDEP 标准特征集，
# 输出 CSV 文件（特征行 × 样本列），缺失值填充。
# 要求：
# - 表达和突变：转置后第一列为 'Gene'，其余列为样本
# - 甲基化：第一列为 'Probe'
# - CNV：第一列为 'Bin'
# 输出文件：*_prediction.csv
# """
#
# import pandas as pd
# import numpy as np
# import os
#
# # ==================== 配置路径 ====================
# # 标准特征列表文件（由 preprocess_tcga_depmap.py 生成，或手动准备）
# STD_GENES_FILE = "../TCGA_PanCancer_Dataset/gene_names.csv"  # 列: gene_symbol
# STD_PROBES_FILE = "../TCGA_PanCancer_Dataset/tcga_meth_features.txt"  # 每行一个探针
# STD_CNA_BINS_FILE = "../TCGA_PanCancer_Dataset/tcga_cnv_features.txt"  # 列: Bin (如 "chr7_5473to5474_10k")
# STD_MUT_GENES_FILE = "../TCGA_PanCancer_Dataset/tcga_mut_genes.txt"
# # 原始数据文件（宽格式，行=样本，列=特征）
# EXPR_FILE = "../TCGA_PanCancer_Dataset/TCGA_Expression_Cleaned.csv"
# METH_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv"
# CNA_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv"
# MUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_Mutation_Cleaned.csv"  # 可选，若无则设为 None
#
# # 输出目录
# OUTPUT_DIR = "deepdep_input"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
#
# def clean_bin_name(bin_str):
#     """去除数字前缀，例如 '128843_chr7_5473to5474_10k' -> 'chr7_5473to5474_10k'"""
#     import re
#     # 匹配：任意数字 + 下划线 + (chr开头的内容)
#     match = re.search(r'^[0-9]+_(.+)$', bin_str)
#     if match:
#         return match.group(1)
#     return bin_str
# # ==================== 辅助函数 ====================
# def load_standard_list(filepath, col_name=None):
#     """加载标准特征列表（txt 每行一个，或 csv 单列）"""
#     if filepath.endswith('.txt'):
#         with open(filepath, 'r') as f:
#             items = [line.strip() for line in f if line.strip()]
#         return items
#     else:
#         df = pd.read_csv(filepath)
#         if col_name is None:
#             # 取第一列
#             col_name = df.columns[0]
#         return df[col_name].dropna().tolist()
#
#
# def align_and_fill(wide_df, standard_features, fill_value=None, fill_method='mean'):
#     """
#     将宽格式（样本行，特征列）对齐到标准特征。
#     返回转置后的 DataFrame（特征行，样本列），缺失值填充。
#
#     参数:
#         wide_df: DataFrame, 索引=样本名，列=特征名（原始特征名）
#         standard_features: list, 标准特征顺序
#         fill_value: 指定填充值（优先于 fill_method）
#         fill_method: 'mean' 或 'zero' 或 'median'
#     返回:
#         aligned_df: DataFrame, 第一列为特征名（列名="Feature"），其余列为样本
#     """
#     # 转置：特征行，样本列
#     transposed = wide_df.T
#     transposed.index.name = 'Feature'
#
#     # 只保留标准特征中存在的列（特征交集）
#     common = [f for f in standard_features if f in transposed.index]
#     missing = set(standard_features) - set(transposed.index)
#     print(f"特征匹配: {len(common)} / {len(standard_features)}，缺失 {len(missing)} 个")
#
#     # 重新索引到标准顺序
#     aligned = transposed.reindex(standard_features)
#
#     # 缺失值填充
#     if fill_value is not None:
#         aligned = aligned.fillna(fill_value)
#     else:
#         if fill_method == 'mean':
#             # 按行（每个特征）填充该特征在其他样本中的均值
#             aligned = aligned.apply(lambda row: row.fillna(row.mean()), axis=1)
#         elif fill_method == 'zero':
#             aligned = aligned.fillna(0)
#         elif fill_method == 'median':
#             aligned = aligned.apply(lambda row: row.fillna(row.median()), axis=1)
#         else:
#             raise ValueError("fill_method 必须是 'mean', 'zero', 或 'median'")
#
#     # 重置索引，将特征名变为第一列
#     aligned = aligned.reset_index()
#     return aligned
#
#
# # # ==================== 1. 加载标准特征 ====================
# print("加载标准特征...")
# std_genes = load_standard_list(STD_GENES_FILE, col_name='gene_symbol')
# std_probes = load_standard_list(STD_PROBES_FILE)  # txt 每行一个
# std_cna_bins = load_standard_list(STD_CNA_BINS_FILE, col_name='Bin')
# std_cna_bins = [clean_bin_name(b) for b in std_cna_bins]
# print("清洗后标准 bin 示例:", std_cna_bins[:5])   # 应该显示 ['chr7_5473to5474_10k', ...]
# print(f"标准基因数: {len(std_genes)}")
# print(f"标准探针数: {len(std_probes)}")
# print(f"标准 CNA bin 数: {len(std_cna_bins)}")
#
# # ==================== 2. 表达数据 ====================
# print("\n处理表达数据...")
# expr_wide = pd.read_csv(EXPR_FILE, index_col=0)  # 行=样本，列=基因
# # 确保列名是基因符号（已由之前预处理器清理）
# expr_aligned = align_and_fill(expr_wide, std_genes, fill_method='mean')
# expr_aligned.to_csv(os.path.join(OUTPUT_DIR, "expression.csv"), index=False)
# print(f"表达输出: {expr_aligned.shape}")
#
# # ==================== 3. 甲基化数据 ====================
# print("\n处理甲基化数据...")
# meth_wide = pd.read_csv(METH_FILE, index_col=0)  # 行=样本，列=探针
# meth_aligned = align_and_fill(meth_wide, std_probes, fill_value=0)  # 甲基化缺失填 0
# meth_aligned.to_csv(os.path.join(OUTPUT_DIR, "methylation.csv"), index=False)
# print(f"甲基化输出: {meth_aligned.shape}")
#
# # ==================== 4. CNV 数据 ====================
# print("\n处理 CNV 数据...")
# cna_wide = pd.read_csv(CNA_FILE, index_col=0)
# # 清洗列名
# cna_wide.columns = [clean_bin_name(c) for c in cna_wide.columns]
# print("原始列名示例:", cna_wide.columns[:5].tolist())
# cna_wide.columns = [clean_bin_name(c) for c in cna_wide.columns]
# print("清洗后列名示例:", cna_wide.columns[:5].tolist())
# print("标准 bin 示例:", std_cna_bins[:5])
# # 注意：用户的 bin 名可能与标准 bin 名完全一致吗？如果不一致需要映射。
# # 这里假设用户的列名已经是 "chrX_starttoend_10k" 格式，与标准列表一致。
# # 如果存在前缀数字（如 "128843_chr7_5473to5474_10k"），则需要提前改名。
# # 提供可选清洗函数：
# def clean_bin_name(bin_str):
#     # 去掉开头的数字和下划线，例如 "128843_chr7_5473to5474_10k" -> "chr7_5473to5474_10k"
#     import re
#     return re.sub(r'^\d+_', '', bin_str)
#
#
# # 如果列名需要清洗，执行：
# cna_wide.columns = [clean_bin_name(c) for c in cna_wide.columns]
# cna_aligned = align_and_fill(cna_wide, std_cna_bins, fill_value=0)
# cna_aligned.to_csv(os.path.join(OUTPUT_DIR, "cnv.csv"), index=False)
# print(f"CNV输出: {cna_aligned.shape}")
# std_mut_genes = load_standard_list(STD_MUT_GENES_FILE, col_name='gene_symbol')
# print(f"标准突变基因数: {len(std_mut_genes)}")
# # ==================== 5. 突变数据（可选） ====================
# print("\n处理 MUT 数据...")
# if MUT_FILE and os.path.exists(MUT_FILE):
#     print("\n处理突变数据...")
#     mut_wide = pd.read_csv(MUT_FILE, index_col=0)   # 行=样本，列=基因，0/1
#     mut_wide = mut_wide.astype(float)
#     mut_aligned = align_and_fill(mut_wide, std_mut_genes, fill_value=0)
#     mut_aligned.to_csv(os.path.join(OUTPUT_DIR, "mutation.csv"), index=False)
#     print(f"突变输出: {mut_aligned.shape}")
#     print("原始列名示例:", mut_wide.columns[:5].tolist())
#     mut_wide.columns = [clean_bin_name(c) for c in mut_wide.columns]
#     #print("清洗后列名示例:", mut_wide.columns[:5].tolist())
#     print("标准 bin 示例:", std_mut_genes[:5])
# else:
#     print("未提供突变文件，跳过突变处理。")
#
# print("\n处理完成！输出文件保存在:", OUTPUT_DIR)

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将 TCGA 宽格式数据（样本行 × 特征列）对齐到 DeepDEP 标准特征集，
输出 CSV 文件（样本行 × 特征列），缺失值填充。
输出格式：第一列为样本名，其余列为特征。
"""

import pandas as pd
import numpy as np
import os
import re
# STD_GENES_FILE = "../TCGA_PanCancer_Dataset/gene_names.csv"  # 列: gene_symbol
# STD_PROBES_FILE = "../TCGA_PanCancer_Dataset/tcga_meth_features.txt"  # 每行一个探针
# STD_CNA_BINS_FILE = "../TCGA_PanCancer_Dataset/tcga_cnv_features.txt"  # 列: Bin (如 "chr7_5473to5474_10k")
# STD_MUT_GENES_FILE = "../TCGA_PanCancer_Dataset/tcga_mut_genes.txt"
# # 原始数据文件（宽格式，行=样本，列=特征）
# EXPR_FILE = "../TCGA_PanCancer_Dataset/TCGA_Expression_Cleaned.csv"
# METH_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv"
# CNA_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv"
# MUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_Mutation_Cleaned.csv"  # 可选，若无则设为 None
# ==================== 配置路径 ====================
STD_GENES_FILE = "../TCGA_PanCancer_Dataset/gene_names.csv"
STD_PROBES_FILE = "../TCGA_PanCancer_Dataset/tcga_meth_features.txt"
STD_CNA_BINS_FILE = "../TCGA_PanCancer_Dataset/tcga_cnv_features.txt"   # 需从 R 包导出
STD_MUT_GENES_FILE = "../TCGA_PanCancer_Dataset/tcga_mut_genes.txt"

EXPR_FILE = "../TCGA_PanCancer_Dataset/TCGA_Expression_Cleaned.csv"
METH_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv"
CNA_FILE  = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv"
MUT_FILE  = "../TCGA_PanCancer_Dataset/TCGA_Mutation_Cleaned.csv"

OUTPUT_DIR = "deepdep_input"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_standard_list(filepath, col_name=None):
    """加载标准特征列表（txt 每行一个，或 csv 单列）"""
    if filepath.endswith('.txt'):
        with open(filepath, 'r') as f:
            items = [line.strip() for line in f if line.strip()]
        return items
    else:
        df = pd.read_csv(filepath)
        if col_name is None:
            col_name = df.columns[0]
        return df[col_name].dropna().tolist()
def clean_bin_name(bin_str):
    """去除数字前缀，例如 '128843_chr7_5473to5474_10k' -> 'chr7_5473to5474_10k'"""
    import re
    # 匹配：任意数字 + 下划线 + (chr开头的内容)
    match = re.search(r'^[0-9]+_(.+)$', bin_str)
    if match:
        return match.group(1)
    return bin_str

def align_and_fill(wide_df, standard_features, fill_value=None, fill_method='mean'):
    """
    将宽格式（样本行，特征列）对齐到标准特征。
    返回转置后的 DataFrame（特征行，样本列），缺失值填充。

    参数:
        wide_df: DataFrame, 索引=样本名，列=特征名（原始特征名）
        standard_features: list, 标准特征顺序
        fill_value: 指定填充值（优先于 fill_method）
        fill_method: 'mean' 或 'zero' 或 'median'
    返回:
        aligned_df: DataFrame, 第一列为特征名（列名="Feature"），其余列为样本
    """
    # 转置：特征行，样本列
    transposed = wide_df.T
    transposed.index.name = 'Feature'

    # 只保留标准特征中存在的列（特征交集）
    common = [f for f in standard_features if f in transposed.index]
    missing = set(standard_features) - set(transposed.index)
    print(f"特征匹配: {len(common)} / {len(standard_features)}，缺失 {len(missing)} 个")

    # 重新索引到标准顺序
    aligned = transposed.reindex(standard_features)

    # 缺失值填充
    if fill_value is not None:
        aligned = aligned.fillna(fill_value)
    else:
        if fill_method == 'mean':
            # 按行（每个特征）填充该特征在其他样本中的均值
            aligned = aligned.apply(lambda row: row.fillna(row.mean()), axis=1)
        elif fill_method == 'zero':
            aligned = aligned.fillna(0)
        elif fill_method == 'median':
            aligned = aligned.apply(lambda row: row.fillna(row.median()), axis=1)
        else:
            raise ValueError("fill_method 必须是 'mean', 'zero', 或 'median'")

    # 重置索引，将特征名变为第一列
    aligned = aligned.reset_index()
    return aligned
def align_features(wide_df, standard_features, fill_value=None, fill_method='mean'):
    """
    将宽格式（样本行，特征列）对齐到标准特征顺序，保持行=样本，列=特征。
    返回 DataFrame（样本名作为索引，列按标准顺序排列），缺失值填充。
    """
    # 只保留标准特征中存在的列
    common = [f for f in standard_features if f in wide_df.columns]
    print(f"特征匹配: {len(common)} / {len(standard_features)}")
    # 重新索引列到标准顺序
    aligned = wide_df.reindex(columns=standard_features)
    # 缺失值填充
    if fill_value is not None:
        aligned = aligned.fillna(fill_value)
    else:
        if fill_method == 'mean':
            aligned = aligned.apply(lambda col: col.fillna(col.mean()), axis=0)
        elif fill_method == 'zero':
            aligned = aligned.fillna(0)
        elif fill_method == 'median':
            aligned = aligned.apply(lambda col: col.fillna(col.median()), axis=0)
    return aligned

# ==================== 加载标准特征 ====================
print("加载标准特征...")
std_genes = load_standard_list(STD_GENES_FILE, col_name='gene_symbol')
std_probes = load_standard_list(STD_PROBES_FILE)
std_cna_bins = load_standard_list(STD_CNA_BINS_FILE, col_name='Bin')
std_mut_genes = load_standard_list(STD_MUT_GENES_FILE, col_name='gene_symbol')
print(f"基因: {len(std_genes)}, 探针: {len(std_probes)}, CNA bin: {len(std_cna_bins)}, 突变基因: {len(std_mut_genes)}")
#
# # ==================== 处理各模态（保留样本索引） ====================
print("\n处理表达数据...")
expr_wide = pd.read_csv(EXPR_FILE, index_col=0)
expr_aligned = align_features(expr_wide, std_genes, fill_method='mean')
expr_aligned.to_csv(os.path.join(OUTPUT_DIR, "expression1.csv"), index=True)
print(f"表达输出形状: {expr_aligned.shape}")
#
print("\n处理甲基化数据...")
meth_wide = pd.read_csv(METH_FILE, index_col=0)
meth_aligned = align_features(meth_wide, std_probes, fill_value=0)
meth_aligned.to_csv(os.path.join(OUTPUT_DIR, "methylation1.csv"), index=True)
print(f"甲基化输出形状: {meth_aligned.shape}")

print("\n处理 CNV 数据...")
cna_wide = pd.read_csv(CNA_FILE, index_col=0)
# 清洗列名
cna_wide.columns = [clean_bin_name(c) for c in cna_wide.columns]
print("原始列名示例:", cna_wide.columns[:5].tolist())
cna_wide.columns = [clean_bin_name(c) for c in cna_wide.columns]
print("清洗后列名示例:", cna_wide.columns[:5].tolist())
std_cna_bins = [clean_bin_name(b) for b in std_cna_bins]
print("标准 bin 示例:", std_cna_bins[:5])
# 注意：用户的 bin 名可能与标准 bin 名完全一致吗？如果不一致需要映射。
# 这里假设用户的列名已经是 "chrX_starttoend_10k" 格式，与标准列表一致。
# 如果存在前缀数字（如 "128843_chr7_5473to5474_10k"），则需要提前改名。
# 提供可选清洗函数：



# 如果列名需要清洗，执行：
cna_wide.columns = [clean_bin_name(c) for c in cna_wide.columns]
cna_aligned = align_features(cna_wide, std_cna_bins, fill_value=0)
cna_aligned.to_csv(os.path.join(OUTPUT_DIR, "cnv1.csv"), index=True)
print(f"CNV输出: {cna_aligned.shape}")
std_mut_genes = load_standard_list(STD_MUT_GENES_FILE, col_name='gene_symbol')
print(f"标准突变基因数: {len(std_mut_genes)}")

print("\n处理 MUT 数据...")
if MUT_FILE and os.path.exists(MUT_FILE):
    print("\n处理突变数据...")
    mut_wide = pd.read_csv(MUT_FILE, index_col=0)   # 行=样本，列=基因，0/1
    mut_wide = mut_wide.astype(float)
    mut_aligned = align_features(mut_wide, std_mut_genes, fill_value=0)
    mut_aligned.to_csv(os.path.join(OUTPUT_DIR, "mutation1.csv"), index=True)
    print(f"突变输出: {mut_aligned.shape}")
    print("原始列名示例:", mut_wide.columns[:5].tolist())
    mut_wide.columns = [clean_bin_name(c) for c in mut_wide.columns]
    #print("清洗后列名示例:", mut_wide.columns[:5].tolist())
    print("标准 bin 示例:", std_mut_genes[:5])
else:
    print("未提供突变文件，跳过突变处理。")
# ==================== 强制样本对齐（可选） ====================
#收集所有模态的样本索引
# all_samples = []
# for filename in os.listdir(OUTPUT_DIR):
#     if filename.endswith("_prediction.csv"):
#         df = pd.read_csv(os.path.join(OUTPUT_DIR, filename), index_col=0)
#         all_samples.append(set(df.index))
# if all_samples:
#     common_samples = sorted(list(set.intersection(*all_samples)))
#     print(f"\n公共样本数: {len(common_samples)}")
#     # 重新保存每个文件，只保留公共样本
#     for filename in os.listdir(OUTPUT_DIR):
#         if filename.endswith("_prediction.csv"):
#             filepath = os.path.join(OUTPUT_DIR, filename)
#             df = pd.read_csv(filepath, index_col=0)
#             df = df.loc[common_samples]
#             df.to_csv(filepath, index=True)
#             print(f"{filename} 样本对齐后形状: {df.shape}")
# else:
#     print("\n未找到任何预测输出文件，跳过样本对齐。")

print("\n处理完成！输出文件保存在:", OUTPUT_DIR)