# analysis/pathway_importance_analysis.py
import pandas as pd
import matplotlib.pyplot as plt

# 1. 加载通路重要性
pathway_imp = pd.read_csv('../result/pathway_importance.csv')
pathway_imp = pathway_imp.sort_values('importance', ascending=False)

# 2. Top 20 通路
print("Top 20 pathways:")
print(pathway_imp.head(20))

# 3. 读取通路名称
with open('../TCGA_PanCancer_Dataset/ReactomePathways.txt', 'r') as f:
    pathway_names = {}
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            pathway_names[parts[0]] = parts[1]

pathway_imp['name'] = pathway_imp['pathway_id'].map(pathway_names)

# 4. 可视化Top 20
top20 = pathway_imp.head(20)
plt.figure(figsize=(12, 10))
plt.barh(top20['name'].str[:40], top20['importance'])
plt.xlabel('Importance Score')
plt.title('Top 20 Pathways')
plt.tight_layout()
plt.savefig('../result/figures/top_pathways.png', dpi=300, bbox_inches='tight')

# 5. 通路类别分析
# 根据通路名称分类：代谢、免疫、细胞周期、信号传导等
def classify_pathway(name):
    if 'metabolism' in name.lower() or 'metabolic' in name.lower():
        return 'Metabolism'
    elif 'immune' in name.lower() or 'immun' in name.lower():
        return 'Immune'
    elif 'cell cycle' in name.lower() or 'mitosis' in name.lower():
        return 'Cell Cycle'
    elif 'signaling' in name.lower() or 'signal' in name.lower():
        return 'Signaling'
    else:
        return 'Other'

pathway_imp['category'] = pathway_imp['name'].apply(classify_pathway)
print(pathway_imp.groupby('category')['importance'].sum().sort_values(ascending=False))