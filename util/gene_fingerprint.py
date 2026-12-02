"""
为基因列表生成功能指纹，基于 MSigDB 的 CGP（Chemical and Genetic Perturbations）基因集。
"""
import numpy as np
import pandas as pd

def parse_gmt(gmt_file):
    signatures = {}
    with open(gmt_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            sig_name = parts[0]
            genes = parts[2:]
            signatures[sig_name] = set(genes)
    return signatures

gmt_file = "../TCGA_PanCancer_Dataset/c2.cp.reactome.v2023.2.Hs.symbols.gmt"
signatures = parse_gmt(gmt_file)
signature_list = list(signatures.keys())
fp_dim = len(signature_list)

# 读取基因列表（与 dependency 列顺序一致）
gene_list = pd.read_csv("../TCGA_PanCancer_Dataset/gene_names.csv", header=None)[0].tolist()

# 创建指纹矩阵 (基因数 × 特征数)
fingerprints = np.zeros((len(gene_list), fp_dim), dtype=np.float32)
for i, gene in enumerate(gene_list):
    for j, sig in enumerate(signature_list):
        if gene in signatures[sig]:
            fingerprints[i, j] = 1.0

np.save("../TCGA_PanCancer_Dataset/gene_fingerprints.npy", fingerprints)