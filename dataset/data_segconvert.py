import pandas as pd

# 读取表达数据（假设第一列是样本ID）
df_exp = pd.read_csv('../TCGA_PanCancer_Dataset/TCGA_Expression_Cleaned.csv', index_col=0)  # 行=样本，列=基因

# 转置：基因变为行，样本变为列
df_exp_T = df_exp.T.reset_index()
df_exp_T.rename(columns={'index': 'Gene'}, inplace=True)

# 保存（注意：样本名中有点，R读取时需设置 check.names=FALSE）
df_exp_T.to_csv('expression_for_Prep4DeepDEP.csv', index=False)

df_meth = pd.read_csv('TCGA_PanCancerAtlas_Methylation_230109.csv', index_col=0)  # 行=样本，列=探针
df_meth_T = df_meth.T.reset_index()
df_meth_T.rename(columns={'index': 'Probe'}, inplace=True)
df_meth_T.to_csv('methylation_for_Prep4DeepDEP.csv', index=False)

import pandas as pd
import re
import numpy as np

# 读取您的宽矩阵（假设第一列是样本ID，列名是 bin ID）
# 例如：df = pd.read_csv("TCGA_CNV_matrix.csv", index_col=0)  # 行=样本，列=bin
# 根据您的截图，第一列名为 'ID'，后续列为 bin 名
df = pd.read_csv("TCGA_PanCancerAtlas_CNA_230109.csv")  # 请替换为实际文件名
# 第一列是样本ID，其余列是bin
sample_col = df.columns[0]
df.set_index(sample_col, inplace=True)

# 准备空列表收集长格式行
records = []

# 正则表达式解析 bin 名称：期望格式如 "1288843_chr7_5473to5474_10k"
# 模式：数字_chr数字_数字to数字_10k
pattern = re.compile(r'\d+_chr(\d+)_(\d+)to(\d+)_10k')

for bin_name in df.columns:
    match = pattern.match(bin_name)
    if not match:
        print(f"跳过无法解析的列: {bin_name}")
        continue
    chrom = int(match.group(1))          # 染色体号（整数）
    start_bin = int(match.group(2))      # 起始bin索引
    end_bin = int(match.group(3))        # 结束bin索引

    # 转换为物理坐标（左闭右闭区间）
    start = start_bin * 10000 + 1
    end = end_bin * 10000

    # 获取该列所有样本的值（可能包含缺失值，假设为数字）
    values = df[bin_name].values

    for sample, seg_mean in zip(df.index, values):
        # 跳过缺失值（如果需要，可用 0 填充，但建议保留）
        if pd.isna(seg_mean):
            continue
        records.append([sample, chrom, start, end, seg_mean])

# 构建 DataFrame
seg_df = pd.DataFrame(records, columns=['CCLE_name', 'Chromosome', 'Start', 'End', 'Segment_Mean'])

# 保存为 .seg 文件（制表符分隔）
seg_df.to_csv("TCGA_CNV_converted.seg", sep='\t', index=False, float_format='%.6f')

print(f"转换完成！共生成 {len(seg_df)} 行记录。")
print("保存为 TCGA_CNV_converted.seg")