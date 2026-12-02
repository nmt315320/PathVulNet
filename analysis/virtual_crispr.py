# analysis/virtual_screen_validation.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# 1. 加载虚拟筛选结果
screen_df = pd.read_csv('../result/virtual_crispr_screen.csv')
selective_genes = pd.read_csv('../result/selective_lethal_genes.csv')

print(f"Total virtual knockouts: {len(screen_df)}")
print(f"Selective lethal genes: {len(selective_genes)}")

# 2. Top 10选择性致死基因
print("Top 10 selective lethal genes:")
print(selective_genes.head(10))

# 3. DepMap验证
depmap_val = pd.read_csv('../result/depmap_validation.csv')
corr, p_val = pearsonr(depmap_val['virtual_effect'], depmap_val['depmap_effect'])
print(f"DepMap validation: r={corr:.4f} (p={p_val:.4f})")

# 4. 散点图
plt.figure(figsize=(8, 6))
plt.scatter(depmap_val['depmap_effect'], depmap_val['virtual_effect'], alpha=0.6)
plt.xlabel('DepMap Gene Effect')
plt.ylabel('Virtual CRISPR Effect')
plt.title(f'Virtual vs. Real CRISPR (r={corr:.3f})')
plt.plot([-1, 0], [-1, 0], 'r--')
plt.savefig('../result/figures/virtual_vs_real_crispr.png', dpi=300, bbox_inches='tight')