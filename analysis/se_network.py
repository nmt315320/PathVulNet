# analysis/se_network.py
import os
import sys

from config import PROJECT_ROOT, DATA_DIR, RESULT_DIR, PRETRAIN_MODEL_PATH
from config import OMICS_FILES, CLINICAL_FILE, TRAIN_INDEX_PATH
from config import OMICS_DICT, DEVICE

import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from scipy.stats import ttest_ind

from config import  check_paths
from model.Transformed_model import TransformedNet
from dataset.dataset import CancerDataset
from torch.utils.data import DataLoader

# 修复：is__available -> is_available
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OMICS_DICT = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}

# 使用 PROJECT_ROOT 构建路径
OMICS_FILES = [
    os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_Expression_230109.csv'),
    os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_Methylation_230109.csv'),
    os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_Mutation_230109.csv'),
    os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_CNA_230109.csv')
]
CLINICAL_FILE = os.path.join(DATA_DIR, 'TCGA_PanCaner_Cinical_Info_230109.csv')
TRAIN_INDEX_PATH = os.path.join(PROJECT_ROOT, 'data', 'TCGA_PanCancer_Data', 'train_data.csv')

def load_model():
    """加载预训练模型"""
    print("Loading model...")
    
    # 检查文件是否存在
    if not os.path.exists(PRETRAIN_MODEL_PATH):
        print(f"[ERROR] Model file not found: {PRETRAIN_MODEL_PATH}")
        return None
    
    # 加载通路映射
    from model.pathway_utils import load_pathway_gene_map
    gene_names_file = os.path.join(DATA_DIR, 'gene_names.csv')
    if not os.path.exists(gene_names_file):
        print(f"[ERROR] gene_names.csv not found: {gene_names_file}")
        return None
    
    gene_names = pd.read_csv(gene_names_file, header=None)[0].tolist()
    pathway_gmt = os.path.join(DATA_DIR, 'ReactomePathways.gmt')
    pathway_gene_map = load_pathway_gene_map(pathway_gmt, gene_names)
    
    # 创建模型
    model = TransformedNet(
        modal_num=4,
        modal_dim=[6016, 6617, 4539, 7460],
        latent_dim=64,
        encoder_hidden_dims=[2048, 512],
        decoder_hidden_dims=[512, 2048],
        omics_data_type=['gaussian', 'gaussian', 'gaussian', 'gaussian'],
        kl_loss_weight=0.01,
        transformer_layers=2,
        transformer_heads=8,
        transformer_dim=512,
        use_moe=True,
        num_experts=3,
        use_pathway_prior=True,
        pathway_gene_map=pathway_gene_map,
        pathway_attention_bias=None,
        use_conditional_vae=False
    )
    
    # 加载权重
    state_dict = torch.load(PRETRAIN_MODEL_PATH, map_location='cpu')
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[WARN] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[WARN] Unexpected keys: {len(unexpected)}")
    
    model = model.to(DEVICE)
    model.eval()
    return model

def main():
    # 检查文件
    check_paths()
    
    # 加载模型
    model = load_model()
    if model is None:
        print("[ERROR] Model loading failed. Please check the model path.")
        return
    
    # 加载数据
    if not os.path.exists(OMICS_FILES[0]):
        print(f"[ERROR] Expression file not found: {OMICS_FILES[0]}")
        return
    
    dataset = CancerDataset(OMICS_FILES, ['gex', 'methy', 'mut', 'cna'],
                           CLINICAL_FILE, TRAIN_INDEX_PATH, fold=1)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False)
    
    print("Testing model inference on one batch...")
    for data in dataloader:
        os_event, os_time, omics_data, cancer_label = data
        input_x = [omics_data['gex'].to(DEVICE), omics_data['methy'].to(DEVICE),
                   omics_data['mut'].to(DEVICE), omics_data['cna'].to(DEVICE)]
        raw_expr = omics_data['gex'].to(DEVICE)
        
        with torch.no_grad():
            output, _ = model(input_x, OMICS_DICT)
            embed = model.get_embedding(input_x, os_event.size(0), OMICS_DICT, raw_expression=raw_expr)
            print(f"Embedding shape: {embed.shape}")
        break
    
    print("Model loaded successfully!")

if __name__ == '__main__':
    main()