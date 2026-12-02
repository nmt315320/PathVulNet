# model/pathway_utils.py
import torch
import numpy as np
import networkx as nx
from typing import List, Dict, Optional
import pandas as pd

def load_pathway_gene_map(gmt_file: str, gene_names: List[str]) -> Dict[str, List[int]]:
    """
    从 GMT 文件加载通路-基因映射，返回字典 {pathway_id: [gene_indices]}。
    gene_names: 数据集中的基因名列表（应与 GMT 中的基因符号匹配）。
    """
    pathway_gene_map = {}
    with open(gmt_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            pathway_id = parts[0]
            genes_in_pathway = set(parts[2:])
            # 找到在 gene_names 中存在的基因索引
            indices = [i for i, g in enumerate(gene_names) if g in genes_in_pathway]
            if indices:
                pathway_gene_map[pathway_id] = indices
    print(f"Loaded {len(pathway_gene_map)} pathways covering {sum(len(v) for v in pathway_gene_map.values())} gene entries")
    return pathway_gene_map

def load_reactome_hierarchy(relation_file: str, species_prefix: str = "R-HSA") -> nx.DiGraph:
    """
    加载 ReactomePathwaysRelation.txt，构建有向图。
    relation_file 每行格式: child\tparent
    """
    G = nx.DiGraph()
    with open(relation_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            child, parent = parts[0], parts[1]
            if child.startswith(species_prefix) and parent.startswith(species_prefix):
                G.add_edge(child, parent)
    print(f"Loaded {G.number_of_nodes()} pathway nodes and {G.number_of_edges()} edges")
    return G

def get_pathway_attention_bias(relation_file: str, pathway_ids: List[str],
                               species_prefix: str = "R-HSA",
                               temperature: float = 1e-3) -> torch.Tensor:
    """
    根据通路层级关系生成注意力偏置矩阵。
    bias[i,j] = temperature 如果通路 i 和 j 有祖先/后代关系（包括自身），否则 0。
    返回 [num_pathways, num_pathways] 的 torch.Tensor。
    """
    G = load_reactome_hierarchy(relation_file, species_prefix)
    # 只保留我们关心的通路
    existing = [pid for pid in pathway_ids if pid in G.nodes]
    missing = set(pathway_ids) - set(existing)
    if missing:
        print(f"Warning: {len(missing)} pathway IDs not found in hierarchy file")
    pathway_ids = existing
    n = len(pathway_ids)
    idx = {pid: i for i, pid in enumerate(pathway_ids)}
    bias = np.zeros((n, n))
    for i, p1 in enumerate(pathway_ids):
        for j, p2 in enumerate(pathway_ids):
            if i == j:
                bias[i, j] = temperature
                continue
            # 检查是否有路径（无向，即祖先或后代）
            if nx.has_path(G, p1, p2) or nx.has_path(G, p2, p1):
                bias[i, j] = temperature
    return torch.tensor(bias, dtype=torch.float32)

def build_pathway_hierarchy_mask(pathway_ids: List[str], relation_file: str, species_prefix: str = "R-HSA") -> torch.Tensor:
    """
    构建通路层级掩码（0/1），1 表示两个通路有层级关系。
    可用于后续注意力偏置。
    """
    G = load_reactome_hierarchy(relation_file, species_prefix)
    n = len(pathway_ids)
    idx = {pid: i for i, pid in enumerate(pathway_ids)}
    mask = torch.zeros(n, n)
    for i, p1 in enumerate(pathway_ids):
        for j, p2 in enumerate(pathway_ids):
            if i == j:
                mask[i, j] = 1
                continue
            if p1 in G and p2 in G and (nx.has_path(G, p1, p2) or nx.has_path(G, p2, p1)):
                mask[i, j] = 1
    return mask


def get_pathway_attention_bias_with_ids(relation_file, pathway_ids, species_prefix='R-HSA', temperature=1e-3):
    """
    与 get_pathway_attention_bias 相同，但返回 (bias_tensor, valid_pathway_ids)
    """
    bias_tensor = get_pathway_attention_bias(relation_file, pathway_ids, species_prefix, temperature)
    # 由于 get_pathway_attention_bias 内部已经过滤了通路，但我们需要知道哪些通路被保留
    # 我们可以重新读取关系文件获取有效通路ID列表
    import networkx as nx
    G = nx.DiGraph()
    with open(relation_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            child, parent = parts[0], parts[1]
            if child.startswith(species_prefix) and parent.startswith(species_prefix):
                G.add_edge(child, parent)
    valid_ids = [pid for pid in pathway_ids if pid in G.nodes]
    return bias_tensor, valid_ids