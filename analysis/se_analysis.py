# analysis/se_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import ttest_ind

# 1. 加载SE结果
se_df = pd.read_csv('../result/se_scores.csv')
sig_se = pd.read_csv('../result/significant_se_pairs.csv')

print(f"Total SE pairs: {len(se_df)}")
print(f"Significant SE pairs: {len(sig_se)}")

# 2. Top SE对
print("Top 10 SE pairs:")
print(sig_se.head(10))

# 3. 按突变基因分组
se_by_mut = sig_se.groupby('mut_gene').size().sort_values(ascending=False)
print("Top 10 mutation genes with most SE partners:")
print(se_by_mut.head(10))

# 4. 按依赖基因分组
se_by_dep = sig_se.groupby('dep_gene').size().sort_values(ascending=False)
print("Top 10 dependency genes with most SE partners:")
print(se_by_dep.head(10))

# 5. 已知SE对验证
known_pairs = [('BRCA1', 'PARP1'), ('PTEN', 'CHD1'), ('KRAS', 'EGFR')]
for mut, dep in known_pairs:
    pair_data = sig_se[(sig_se['mut_gene'] == mut) & (sig_se['dep_gene'] == dep)]
    if len(pair_data) > 0:
        print(f"✓ Found known SE pair: {mut}-{dep} (p={pair_data.iloc[0]['p_value']:.4f})")
    else:
        # 检查是否在非显著列表中
        all_pair = se_df[(se_df['mut_gene'] == mut) & (se_df['dep_gene'] == dep)]
        if len(all_pair) > 0:
            print(f"  {mut}-{dep}: mean SE={all_pair['se_score'].mean():.4f} (not significant)")
        else:
            print(f"✗ {mut}-{dep}: not found")

# 6. 可视化SE网络（按癌症类型分组）
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
for ax, cancer in enumerate(['BRCA', 'LUAD', 'COAD', 'HNSC', 'GBM', 'OV']):
    # 筛选该癌种的SE对
    # 需要样本标签信息
    pass