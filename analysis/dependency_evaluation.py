# analysis/dependency_evaluation.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# 1. 加载预测结果
data = np.load('../result/dependency_predictions_fold0.npz')
predictions = data['predictions']
true_labels = data['true_labels']
gene_indices = data['gene_indices']

# 2. 整体相关性
overall_rho, overall_p = pearsonr(true_labels, predictions)
print(f"Overall Pearson r: {overall_rho:.4f} (p={overall_p:.2e})")

# 3. 按基因计算相关性
unique_genes = np.unique(gene_indices)
per_gene_rho = []
for g in unique_genes:
    mask = gene_indices == g
    if mask.sum() > 1:
        r, _ = pearsonr(true_labels[mask], predictions[mask])
        per_gene_rho.append(r)

print(f"Average per-gene r: {np.mean(per_gene_rho):.4f}")
print(f"Median per-gene r: {np.median(per_gene_rho):.4f}")

# 4. 散点图
plt.figure(figsize=(8, 8))
plt.scatter(true_labels, predictions, alpha=0.3, s=5)
plt.plot([-2, 2], [-2, 2], 'r--', linewidth=1)
plt.xlabel('True Dependency Score')
plt.ylabel('Predicted Dependency Score')
plt.title(f'Dependency Prediction (r={overall_rho:.3f})')
plt.savefig('../result/figures/dependency_scatter.png', dpi=300, bbox_inches='tight')

# 5. 按癌症类型分析（需要样本标签）
# 如果保存了样本对应的癌症类型，可以分组分析