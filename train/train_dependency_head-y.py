import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from tqdm import tqdm

from model.Transformed_model import TransformedNet, DependencyPredictor
from model.pathway_utils import load_pathway_gene_map, get_pathway_attention_bias
from dataset.depmap_dataset import DepMapDataset

# ==================== 配置参数 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

PRETRAIN_MODEL_PATH = '../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt'
DEPENDENCY_HEAD_PATH = '../result/dependency_head.pt'

MODAL_NUM = 4
#MODAL_DIM = [6016, 6617, 4539, 7460]

LATENT_DIM = 64
ENCODER_HIDDEN_DIMS = [2048, 512]
DECODER_HIDDEN_DIMS = [512, 2048]
TRANSFORMER_LAYERS = 2
TRANSFORMER_HEADS = 8
TRANSFORMER_DIM = 512
USE_MOE = True
NUM_EXPERTS = 3
EXPERT_HIDDEN_DIM = 128
USE_PATHWAY_PRIOR = False          # ★ 与预训练模型一致，关闭通路先验
KL_LOSS_WEIGHT = 0.01

GENE_NAMES_FILE = '../TCGA_PanCancer_Dataset/gene_names.csv'
PATHWAY_GMT = '../TCGA_PanCancer_Dataset/Reactome_2024.gmt'
PATHWAY_RELATION_FILE = '../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt'
DEPMAP_OMICS_DIR = '../dataset/deepdep_input/'
DEPMAP_EFFECT_FILE = '../TCGA_PanCancer_Dataset/CRISPRGeneEffect.csv'
GENE_FINGERPRINT_NPY = '../TCGA_PanCancer_Dataset/gene_fingerprints.npy'

BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 5
# 注意：去掉 limit_pair_num 参数，不使用

# 加载基因列表
with open(GENE_NAMES_FILE, 'r') as f:
    gene_names = [line.strip() for line in f]

pathway_gene_map = load_pathway_gene_map(PATHWAY_GMT, gene_names)
pathway_ids = list(pathway_gene_map.keys())
pathway_attention_bias = get_pathway_attention_bias(PATHWAY_RELATION_FILE, pathway_ids, species_prefix='R-HSA', temperature=1e-3)

omics = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
omics_data_type = ['gaussian', 'gaussian', 'gaussian', 'gaussian']



# 加载数据集（不使用 limit_pair_num）
print("Loading DepMap dataset...")
dataset = DepMapDataset(
    omics_dir=DEPMAP_OMICS_DIR,

        dependency_file='../dataset/dependency.csv'
    #gene_effect_file=DEPMAP_EFFECT_FILE,
    #gene_fingerprints_npy=GENE_FINGERPRINT_NPY,

    # 注意：去掉 limit_pair_num
)
MODAL_DIM = [
    dataset.expr.shape[1],
    dataset.meth.shape[1],
    dataset.mut.shape[1],
    dataset.cnv.shape[1]
]
# 构建特征提取器
print("Building feature extractor...")
pretrained_net = TransformedNet(
    modal_num=MODAL_NUM,
    modal_dim=MODAL_DIM,
    latent_dim=LATENT_DIM,
    encoder_hidden_dims=ENCODER_HIDDEN_DIMS,
    decoder_hidden_dims=DECODER_HIDDEN_DIMS,
    omics_data_type=omics_data_type,
    kl_loss_weight=KL_LOSS_WEIGHT,
    transformer_layers=TRANSFORMER_LAYERS,
    transformer_heads=TRANSFORMER_HEADS,
    transformer_dim=TRANSFORMER_DIM,
    use_moe=USE_MOE,
    num_experts=NUM_EXPERTS,
    expert_hidden_dim=EXPERT_HIDDEN_DIM,
    use_pathway_prior=USE_PATHWAY_PRIOR,
    pathway_gene_map=pathway_gene_map,
    pathway_attention_bias=pathway_attention_bias
)
pretrained_net.load_state_dict(torch.load(PRETRAIN_MODEL_PATH, map_location='cpu'))
pretrained_net = pretrained_net.to(DEVICE)
for param in pretrained_net.parameters():
    param.requires_grad = False
pretrained_net.eval()
print("Feature extractor loaded and frozen.")
# 划分训练/验证集
from sklearn.model_selection import train_test_split
train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=0.2, random_state=42)
train_dataset = torch.utils.data.Subset(dataset, train_idx)
val_dataset = torch.utils.data.Subset(dataset, val_idx)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
print(f"Train pairs: {len(train_dataset)}, Val pairs: {len(val_dataset)}")

# 获取指纹维度
_, _, sample_fp = dataset[0]
fingerprint_dim = sample_fp.shape[0]
print(f"Fingerprint dimension: {fingerprint_dim}")

model = DependencyPredictor(pretrained_net, fingerprint_dim=fingerprint_dim)
model = model.to(DEVICE)

optimizer = torch.optim.Adam(model.regressor.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
criterion = nn.MSELoss()

best_val_loss = float('inf')
patience_counter = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
    for omics_dict, labels, fingerprints in loop:
        input_x = [omics_dict['gex'].to(DEVICE), omics_dict['methy'].to(DEVICE),
                   omics_dict['mut'].to(DEVICE), omics_dict['cna'].to(DEVICE)]
        raw_expr = omics_dict['gex'].to(DEVICE)
        labels = labels.to(DEVICE)
        fingerprints = fingerprints.to(DEVICE)

        optimizer.zero_grad()

        pred = model(input_x, len(input_x[0]), omics, raw_expression=raw_expr, gene_fingerprints=fingerprints)
        loss = criterion(pred, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.regressor.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0
    preds, targets = [], []
    with torch.no_grad():
        for omics_dict, labels, fingerprints in tqdm(val_loader, desc="Validating"):
            input_x = [omics_dict['gex'].to(DEVICE), omics_dict['methy'].to(DEVICE),
                       omics_dict['mut'].to(DEVICE), omics_dict['cna'].to(DEVICE)]
            raw_expr = omics_dict['gex'].to(DEVICE)
            labels = labels.to(DEVICE)
            fingerprints = fingerprints.to(DEVICE)
            pred = model(input_x, len(input_x[0]), omics, raw_expression=raw_expr, gene_fingerprints=fingerprints)
            loss = criterion(pred, labels)
            val_loss += loss.item()
            preds.extend(pred.cpu().numpy())
            targets.extend(labels.cpu().numpy())
    val_loss /= len(val_loader)
    r2 = r2_score(targets, preds)
    print(f"Epoch {epoch+1}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}, R^2 {r2:.4f}")

    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), DEPENDENCY_HEAD_PATH)
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

print(f"Training finished. Best validation loss: {best_val_loss:.4f}. Model saved to {DEPENDENCY_HEAD_PATH}")