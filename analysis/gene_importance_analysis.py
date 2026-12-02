# analysis/gene_importance_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 加载基因重要性
gene_imp = pd.read_csv('../result/gene_importance.csv')
gene_imp = gene_imp.sort_values('importance', ascending=False)

# 2. Top 20 基因
print("Top 20 genes:")
print(gene_imp.head(20))

# 3. 与COSMIC Cancer Gene Census对比
cosmic_genes = ['TP53', 'KRAS', 'EGFR', 'BRAF', 'PIK3CA', 'PTEN', 'BRCA1', 'BRCA2']
gene_imp['in_cosmic'] = gene_imp['gene'].isin(cosmic_genes)
cosmic_rank = gene_imp[gene_imp['in_cosmic']].head(10)
print("COSMIC genes in top ranks:")
print(cosmic_rank)

# 4. 可视化Top 30
top30 = gene_imp.head(30)
plt.figure(figsize=(12, 8))
colors = ['red' if g in cosmic_genes else 'blue' for g in top30['gene']]
plt.barh(top30['gene'], top30['importance'], color=colors)
plt.xlabel('Importance Score')
plt.title('Top 30 Genes by Integrated Gradients')
plt.savefig('../result/figures/top_genes.png', dpi=300, bbox_inches='tight')