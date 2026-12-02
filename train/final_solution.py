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

# ---------- TCGA 特征列表文件路径 ----------
GENE_NAMES_FILE = '../TCGA_PanCancer_Dataset/gene_names.csv'
METH_FEATURES_FILE = '../TCGA_PanCancer_Dataset/tcga_meth_features.txt'
MUT_GENES_FILE = '../TCGA_PanCancer_Dataset/tcga_mut_genes.txt'
CNV_FEATURES_FILE = '../TCGA_PanCancer_Dataset/tcga_cnv_features.txt'

PATHWAY_GMT = '../TCGA_PanCancer_Dataset/Reactome_2024.gmt'
PATHWAY_RELATION_FILE = '../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt'

DEPMAP_OMICS_DIR = '../dataset/omics/'
DEPMAP_EFFECT_FILE = '../TCGA_PanCancer_Dataset/CRISPRGeneEffect.csv'
GENE_FINGERPRINT_NPY = '../TCGA_PanCancer_Dataset/gene_fingerprints.npy'

BATCH_SIZE = 64
EPOCHS = 1
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 5

# ========== 1. 加载 TCGA 特征列表 ==========
print("Loading TCGA feature lists...")
tcga_genes = pd.read_csv(GENE_NAMES_FILE)['gene_symbol'].tolist()
with open(METH_FEATURES_FILE, 'r') as f:
    tcga_meth = [line.strip() for line in f]
with open(MUT_GENES_FILE, 'r') as f:
    tcga_mut = [line.strip() for line in f]
with open(CNV_FEATURES_FILE, 'r') as f:
    tcga_cnv = [line.strip() for line in f]

print(f"TCGA features: genes={len(tcga_genes)}, meth={len(tcga_meth)}, mut={len(tcga_mut)}, cnv={len(tcga_cnv)}")

# ========== 2. 加载 DepMap 数据集（强制对齐）==========
print("Loading DepMap dataset with alignment...")
dataset = DepMapDataset(
    omics_dir=DEPMAP_OMICS_DIR,
    dependency_file='../dataset/dependency.csv',
    gene_fingerprints_npy=GENE_FINGERPRINT_NPY,
    tcga_gene_list=tcga_genes,
    tcga_meth_list=tcga_meth,
    tcga_mut_list=tcga_mut,
    tcga_cnv_list=tcga_cnv
)

# ========== 3. 模型配置 ==========
MODAL_NUM = 4
MODAL_DIM = [len(tcga_genes), len(tcga_meth), len(tcga_mut), len(tcga_cnv)]
LATENT_DIM = 64
ENCODER_HIDDEN_DIMS = [2048, 512]
DECODER_HIDDEN_DIMS = [512, 2048]
TRANSFORMER_LAYERS = 2
TRANSFORMER_HEADS = 8
TRANSFORMER_DIM = 512
USE_MOE = True
NUM_EXPERTS = 3
EXPERT_HIDDEN_DIM = 128
USE_PATHWAY_PRIOR = False   # 与预训练模型保持一致
KL_LOSS_WEIGHT = 0.01

omics = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
omics_data_type = ['gaussian', 'gaussian', 'gaussian', 'gaussian']

# 加载通路映射（即使 USE_PATHWAY_PRIOR=False，预训练模型可能仍需要这些对象以加载 state_dict）
print("Loading pathway mapping for consistency...")
with open(GENE_NAMES_FILE, 'r') as f:
    gene_names = [line.strip() for line in f]
pathway_gene_map = load_pathway_gene_map(PATHWAY_GMT, gene_names)
pathway_ids = list(pathway_gene_map.keys())
pathway_attention_bias = get_pathway_attention_bias(PATHWAY_RELATION_FILE, pathway_ids, species_prefix='R-HSA', temperature=1e-3)

# ========== 4. 构建预训练特征提取器 ==========
print("Building feature extractor from pretrained model...")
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

# ========== 5. 划分训练/验证集 ==========
from sklearn.model_selection import train_test_split
train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=0.2, random_state=42)
train_dataset = torch.utils.data.Subset(dataset, train_idx)
val_dataset = torch.utils.data.Subset(dataset, val_idx)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
print(f"Train pairs: {len(train_dataset)}, Val pairs: {len(val_dataset)}")

# ========== 6. 构建 DependencyPredictor ==========
# 获取指纹维度（从 dataset 中任意一个样本的 fingerprint 得到）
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

# ========== 7. 训练循环 ==========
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
        # 注意：DependencyPredictor.forward 需要传入 gene_fingerprints
        pred = model(input_x, len(input_x[0]), omics, raw_expression=raw_expr, gene_fingerprints=fingerprints)
        loss = criterion(pred, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.regressor.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    train_loss /= len(train_loader)

    # 验证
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

"""
synthetic_lethality_scan.py
使用训练好的依赖预测头，对每个样本进行虚拟扰动，计算合成致死分数。
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import ttest_ind
from collections import defaultdict
  # 使用上面新定义的类
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.Transformed_model import TransformedNet, DependencyPredictor
from model.pathway_utils import load_pathway_gene_map, get_pathway_attention_bias
#from train_dependency_head import *
from model.DependencyPredictor import *
# 配置（与训练时一致）
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PRETRAIN_MODEL_PATH = '../model/model_dict/TCGA_pancancer_pretrain_model_fold0_dim64.pt'
DEPENDENCY_HEAD_PATH = '../result/dependency_head.pt'

# 数据路径（使用相同的 DepMap 数据）
DEPMAP_OMICS_DIR = '../dataset/omics/'
DEPMAP_SAMPLE_INFO = '../../dataset/omics/sample_info.csv'

# 模型参数（同预训练）
MODAL_NUM = 4
MODAL_DIM = [6016, 6617, 4539, 7460]
LATENT_DIM = 64
ENCODER_HIDDEN_DIMS = [2048, 512]
DECODER_HIDDEN_DIMS = [512, 2048]
TRANSFORMER_LAYERS = 2
TRANSFORMER_HEADS = 8
TRANSFORMER_DIM = 512
USE_MOE = True
NUM_EXPERTS = 3
EXPERT_HIDDEN_DIM = 128
USE_PATHWAY_PRIOR = True
KL_LOSS_WEIGHT = 0.01

# 基因名文件
GENE_NAMES_FILE = '../TCGA_PanCancer_Dataset/gene_names.csv'
PATHWAY_GMT = '../TCGA_PanCancer_Dataset/Reactome_2024.gmt'
PATHWAY_RELATION_FILE = '../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt'
with open(GENE_NAMES_FILE, 'r') as f:
    gene_names = [line.strip() for line in f]
# 输出结果路径
RESULT_CSV = '../results/synthetic_lethality_scores.csv'

# 需要扰动的驱动基因列表（可自定义）
DRIVER_GENES = ['KRAS', 'TP53', 'PTEN', 'BRAF', 'EGFR', 'IDH1']
# 目标基因列表（扫描所有基因，或限制为某子集）
TARGET_GENES = None   # None 表示所有基因

# ==================== 加载数据 ====================
with open(GENE_NAMES_FILE, 'r') as f:
    gene_names = [line.strip() for line in f]
print(f"Total genes: {len(gene_names)}")

# 加载通路数据（用于预训练模型，但不一定需要用于依赖头）
pathway_gene_map = load_pathway_gene_map(PATHWAY_GMT, gene_names)
pathway_ids = list(pathway_gene_map.keys())
pathway_attention_bias = get_pathway_attention_bias(PATHWAY_RELATION_FILE, pathway_ids, species_prefix='R-HSA', temperature=1e-3)

# 加载 DepMap 细胞系数据（与训练时相同的格式）
print("Loading DepMap omics data for scanning...")
expr_df = pd.read_csv(os.path.join(DEPMAP_OMICS_DIR, 'expression.csv'), index_col=0)
methyl_df = pd.read_csv(os.path.join(DEPMAP_OMICS_DIR, 'methylation.csv'), index_col=0)
mut_df = pd.read_csv(os.path.join(DEPMAP_OMICS_DIR, 'mutation.csv'), index_col=0)
cnv_df = pd.read_csv(os.path.join(DEPMAP_OMICS_DIR, 'cnv.csv'), index_col=0)

# 对齐基因
common_genes = set(expr_df.columns) & set(methyl_df.columns) & set(mut_df.columns) & set(cnv_df.columns) & set(gene_names)
gene_names_subset = list(common_genes)
expr_df = expr_df[gene_names_subset]
methyl_df = methyl_df[gene_names_subset]
mut_df = mut_df[gene_names_subset]
cnv_df = cnv_df[gene_names_subset]

# 获取样本列表
sample_ids = list(expr_df.index)
# 可选：过滤出有突变信息的样本
sample_ids = [s for s in sample_ids if s in mut_df.index]

# 构建样本突变的原始状态矩阵（便于查询）
mut_status = mut_df.values  # DataFrame (samples x genes)
sample_to_idx = {s: i for i, s in enumerate(sample_ids)}
gene_to_idx = {g: i for i, g in enumerate(gene_names_subset)}

# ==================== 构建模型 ====================
# 加载预训练特征提取器
print("Building feature extractor...")
pretrained_net = TransformedNet(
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
    expert_hidden_dim=128,
    use_pathway_prior=False,
    pathway_gene_map=None,
    pathway_attention_bias=None
)
pretrained_net.load_state_dict(torch.load(PRETRAIN_MODEL_PATH, map_location='cpu'))
pretrained_net = pretrained_net.to(DEVICE)
pretrained_net.eval()
for param in pretrained_net.parameters():
    param.requires_grad = False
fingerprint_npy = "../TCGA_PanCancer_Dataset/gene_fingerprints.npy"
fingerprint_tensor = torch.from_numpy(np.load(fingerprint_npy)).float().to(DEVICE)
# 加载依赖预测头
dep_head = DependencyPredictor(pretrained_net, fingerprint_dim=fingerprint_dim)
dep_head.load_state_dict(torch.load(DEPENDENCY_HEAD_PATH, map_location='cpu'))
dep_head = dep_head.to(DEVICE)
dep_head.eval()

# ==================== 辅助函数 ====================
def get_omics_tensors(sample_id):
    """返回样本的组学张量（已对齐基因顺序）"""
    return {
        'gex': torch.tensor(expr_df.loc[sample_id].values, dtype=torch.float32).unsqueeze(0).to(DEVICE),
        'methy': torch.tensor(methyl_df.loc[sample_id].values, dtype=torch.float32).unsqueeze(0).to(DEVICE),
        'mut': torch.tensor(mut_df.loc[sample_id].values, dtype=torch.float32).unsqueeze(0).to(DEVICE),
        'cna': torch.tensor(cnv_df.loc[sample_id].values, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    }

def predict_dependency(sample_omics, target_gene):
    """
    sample_omics: dict with tensors 'gex','methy','mut','cna' (batch=1)
    target_gene_index: int index of the gene in `gene_names_subset`
    """
    with torch.no_grad():
        # 准备输入列表
        input_x = [sample_omics['gex'], sample_omics['methy'],
                   sample_omics['mut'], sample_omics['cna']]
        raw_expr = sample_omics['gex']
        gene_idx_tensor = torch.tensor([target_gene_index], device=DEVICE)
        score = dep_head(input_x, 1, omics, raw_expr, gene_idx_tensor)
    return score.item()

# 由于上述限制，我们改为扫描一个固定目标基因（例如 EGFR）来演示流程。
# 实际应用中，你需要将 DependencyHead 改为接收基因指纹，或者为每个目标基因分别训练。
# 这里我们仅展示对单个目标基因的扰动计算。

TARGET_GENE = 'EGFR'   # 示例目标基因

def get_mutation_status(sample_omics, driver_gene):
    idx = gene_to_idx[driver_gene]
    return sample_omics['mut'][0, idx].item()

def perturb_mutation(sample_omics, driver_gene_idx, new_status):
    new_mut = sample_omics['mut'].clone()
    new_mut[0, driver_gene_idx] = new_status
    perturbed = sample_omics.copy()
    perturbed['mut'] = new_mut
    return perturbed

# ==================== 扫描 ====================
results = []
for sample_id in tqdm(sample_ids[:100], desc="Scanning samples"):
    sample_omics = get_omics_tensors(sample_id)
    for driver in DRIVER_GENES:
        driver_idx = gene_to_idx[driver]
        original_status = get_mutation_status(sample_omics, driver_idx)
        new_status = 1 - original_status
        perturbed = perturb_mutation(sample_omics, driver_idx, new_status)
        # 预测对目标基因的依赖性（原始 vs 扰动后）
        base_dep = predict_dependency(sample_omics, target_gene_idx)
        new_dep = predict_dependency(perturbed, target_gene_idx)
        se_score = new_dep - base_dep   # 负值表示扰动后更依赖（合成致死）
        results.append({
            'sample': sample_id,
            'driver': driver,
            'target': TARGET_GENE,
            'original_status': original_status,
            'base_dependency': base_dep,
            'perturbed_dependency': new_dep,
            'se_score': se_score
        })

# 聚合结果：对每个 (driver, target) 计算平均 se_score 和 t-test
df = pd.DataFrame(results)
summary = []
for (driver, target), group in df.groupby(['driver', 'target']):
    se_scores = group['se_score'].values
    # 与0比较的 t-test（单侧，检验是否显著小于0）
    t_stat, p_val = ttest_ind(se_scores, np.zeros_like(se_scores), alternative='less')
    summary.append({
        'driver': driver,
        'target': target,
        'mean_se_score': np.mean(se_scores),
        'std_se_score': np.std(se_scores),
        't_stat': t_stat,
        'p_value': p_val,
        'n_samples': len(se_scores)
    })
summary_df = pd.DataFrame(summary)
summary_df.to_csv(RESULT_CSV, index=False)
print(f"Results saved to {RESULT_CSV}")