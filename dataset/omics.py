#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 TCGA 表达矩阵：去掉列名的 'exp_' 前缀，并可选去重。
用法： python clean_tcga_expression.py
"""

import os
import pandas as pd

# ========== 配置 ==========v
TCGA_EXP_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Expression_230109.csv"
EXPR_OUTPUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_Expression_Cleaned.csv"
TCGA_MUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Mutation_230109.csv"
MUT_OUTPUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_Mutation_Cleaned.csv"
TCGA_MET_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv"
MET_OUTPUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_Methylation_Cleaned.csv"
TCGA_CNA_FILE = "../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv"
CNA_OUTPUT_FILE = "../TCGA_PanCancer_Dataset/TCGA_CNA_Cleaned.csv"
REMOVE_DUPLICATE_COLUMNS = True   # 是否删除重复的基因列（保留第一次出现）

def main():
    # print(f"正在读取文件: {TCGA_EXP_FILE}")
    # df = pd.read_csv(TCGA_EXP_FILE, index_col=0)
    #
    # print(f"原始形状: {df.shape}")
    # print(f"原始列数: {len(df.columns)}")
    # # 修改列名：去掉 "exp_" 前缀
    # new_columns = []
    # for col in df.columns:
    #     if col.startswith('exp_'):
    #         new_col = col[4:]  # 去掉前4个字符 "exp_"
    #     else:
    #         new_col = col
    #     new_columns.append(new_col)
    # df.columns = new_columns
    #
    # # 可选：删除重复列
    # if REMOVE_DUPLICATE_COLUMNS:
    #     # 去重，保留第一次出现的列
    #     df = df.loc[:, ~df.columns.duplicated(keep='first')]
    #     print(f"去重后列数: {len(df.columns)}")
    # # 保存
    # os.makedirs(os.path.dirname(EXPR_OUTPUT_FILE), exist_ok=True)
    # df.to_csv(EXPR_OUTPUT_FILE)
    # print(f"处理后的文件已保存至: {EXPR_OUTPUT_FILE}")

    # print(f"正在读取文件: {TCGA_MUT_FILE}")
    # df1 = pd.read_csv(TCGA_MUT_FILE, index_col=0)
    #
    # print(f"原始形状: {df1.shape}")
    # print(f"原始列数: {len(df1.columns)}")
    # # 修改列名：去掉 "exp_" 前缀
    # new_columns = []
    # for col in df1.columns:
    #     if col.startswith('mut_'):
    #         new_col = col[4:]  # 去掉前4个字符 "exp_"
    #     else:
    #         new_col = col
    #     new_columns.append(new_col)
    # df1.columns = new_columns
    #
    # # 可选：删除重复列
    # if REMOVE_DUPLICATE_COLUMNS:
    #     # 去重，保留第一次出现的列
    #     df1 = df1.loc[:, ~df1.columns.duplicated(keep='first')]
    #     print(f"去重后列数: {len(df1.columns)}")
    # # 保存
    # os.makedirs(os.path.dirname(MUT_OUTPUT_FILE), exist_ok=True)
    # df1.to_csv(MUT_OUTPUT_FILE)
    # print(f"处理后的文件已保存至: {MUT_OUTPUT_FILE}")

    print(f"正在读取文件: {TCGA_MET_FILE}")
    df2 = pd.read_csv(TCGA_MET_FILE, index_col=0)

    print(f"原始形状: {df2.shape}")
    print(f"原始列数: {len(df2.columns)}")
    # 修改列名：去掉 "exp_" 前缀
    new_columns = []
    for col in df2.columns:
        if col.startswith('exp_'):
            new_col = col[4:]  # 去掉前4个字符 "exp_"
        else:
            new_col = col
        new_columns.append(new_col)
    df2.columns = new_columns

    # 可选：删除重复列
    if REMOVE_DUPLICATE_COLUMNS:
        # 去重，保留第一次出现的列
        df2 = df2.loc[:, ~df2.columns.duplicated(keep='first')]
        print(f"去重后列数: {len(df2.columns)}")
    # 保存
    os.makedirs(os.path.dirname(MET_OUTPUT_FILE), exist_ok=True)
    df2.to_csv(MET_OUTPUT_FILE)
    print(f"处理后的文件已保存至: {MET_OUTPUT_FILE}")

    print(f"正在读取文件: {TCGA_CNA_FILE}")
    df3 = pd.read_csv(TCGA_CNA_FILE, index_col=0)

    print(f"原始形状: {df3.shape}")
    print(f"原始列数: {len(df3.columns)}")
    # 修改列名：去掉 "exp_" 前缀
    new_columns = []
    for col in df3.columns:
        if col.startswith('exp_'):
            new_col = col[4:]  # 去掉前4个字符 "exp_"
        else:
            new_col = col
        new_columns.append(new_col)
    df3.columns = new_columns

    # 可选：删除重复列
    if REMOVE_DUPLICATE_COLUMNS:
        # 去重，保留第一次出现的列
        df3 = df3.loc[:, ~df3.columns.duplicated(keep='first')]
        print(f"去重后列数: {len(df3.columns)}")
    # 保存
    os.makedirs(os.path.dirname(CNA_OUTPUT_FILE), exist_ok=True)
    df3.to_csv(CNA_OUTPUT_FILE)
    print(f"处理后的文件已保存至: {CNA_OUTPUT_FILE}")
if __name__ == "__main__":
    main()