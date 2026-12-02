# analysis/pathway_network_analysis.py
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# 1. 加载通路交互网络
edges = pd.read_csv('../result/pathway_interaction_network.csv')
print(f"Total edges: {len(edges)}")

# 2. 度分布
G = nx.from_pandas_edgelist(edges, 'source', 'target', edge_attr='weight')
degrees = dict(G.degree())
hub_pathways = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]
print("Hub pathways:")
for p, d in hub_pathways:
    print(f"  {p}: degree={d}")

# 3. 通路名称映射
with open('../TCGA_PanCancer_Dataset/ReactomePathways.txt', 'r') as f:
    pathway_names = {}
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            pathway_names[parts[0]] = parts[1]

hub_with_names = [(pathway_names.get(p, p), d) for p, d in hub_pathways]
print("Hub pathways (with names):")
for name, d in hub_with_names:
    print(f"  {name}: degree={d}")

# 4. 社区检测
from community import community_louvain
partition = community_louvain.best_partition(G)
communities = pd.DataFrame({
    'pathway': list(partition.keys()),
    'community': list(partition.values())
})
print(f"Number of communities: {len(communities['community'].unique())}")