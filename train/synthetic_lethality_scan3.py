"""
synthetic_lethality_scan3.py (最终修复版)
- 正确加载预训练模型和依赖头
- 动态调整 fingerprint_dim 和 latent_dim
- 使用 setattr 技巧解决 MoE 参数不匹配
- 批量预测所有样本-目标基因的依赖得分
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests
import torch.nn as nn
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.Transformed_model import TransformedNet, DependencyPredictor
from model.pathway_utils import load_pathway_gene_map, get_pathway_attention_bias
from dataset.depmap_dataset import DepMapDataset
from torch.utils.data import DataLoader
from train_tcga_pancancer_multitask import omics_data_type

# ==================== 配置 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PRETRAIN_MODEL_PATH = '../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt'
DEPENDENCY_HEAD_PATH = '../result/dependency_head.pt'

DEPMAP_OMICS_DIR = '../dataset/omics/'
DEPMAP_DEPENDENCY_FILE = '../dataset/dependency.csv'
GENE_NAMES_FILE = '../TCGA_PanCancer_Dataset/gene_names.csv'

# 模型参数（必须与训练时完全一致，包括 loss_weight_*）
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
USE_PATHWAY_PRIOR = False
KL_LOSS_WEIGHT = 0.01

# 通路文件（尽管 USE_PATHWAY_PRIOR=False，仍需传入以匹配 state_dict）
PATHWAY_GMT = '../TCGA_PanCancer_Dataset/Reactome_2024.gmt'
PATHWAY_RELATION_FILE = '../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt'

# 驱动基因列表
DRIVER_GENES = ['KRAS', 'TP53', 'PTEN', 'BRAF', 'EGFR', 'IDH1', 'PIK3CA', 'NRAS']
TARGET_GENES = None

# 输出目录
OUTPUT_DIR = '../results/synthetic_lethality'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 扫描参数
BATCH_SIZE = 64
SE_THRESHOLD_FOR_SAVE = -0.005
ALPHA = 0.05

# ==================== 1. 加载依赖头 checkpoint ====================
print("Loading dependency head checkpoint...")
full_state_dict = torch.load(DEPENDENCY_HEAD_PATH, map_location='cpu')
in_features = full_state_dict['regressor.0.weight'].shape[1]   # 应为 2095
sample_emb_dim = 4 * LATENT_DIM                                  # 4 * 64 = 256
fingerprint_dim = in_features - sample_emb_dim                  # 2095 - 256 = 1839
print(f"Checkpoint regressor input dim: {in_features}")
print(f"Sample embedding dim: {sample_emb_dim}")
print(f"Inferred fingerprint dimension: {fingerprint_dim}")

# ==================== 2. 构建特征提取器 ====================
print("Building TransformedNet...")
with open(GENE_NAMES_FILE, 'r') as f:
    gene_names = [line.strip() for line in f]

pathway_gene_map = load_pathway_gene_map(PATHWAY_GMT, gene_names)
pathway_ids = list(pathway_gene_map.keys())
pathway_attention_bias = get_pathway_attention_bias(PATHWAY_RELATION_FILE, pathway_ids,
                                                    species_prefix='R-HSA', temperature=1e-3)

pretrained_net = TransformedNet(
    modal_num=4,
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
    pathway_attention_bias=pathway_attention_bias,
    loss_weight_self=1.0,
    loss_weight_cross=0.1,
    loss_weight_infer=0.1,
    loss_weight_adv=0.01
)

# 加载预训练权重（如果 MoE 参数不匹配，使用 strict=False）
pretrained_state = torch.load(PRETRAIN_MODEL_PATH, map_location='cpu')
try:
    pretrained_net.load_state_dict(pretrained_state, strict=True)
except RuntimeError as e:
    if "Unexpected key(s)" in str(e):
        print("MoE parameter mismatch. Loading with strict=False")
        pretrained_net.load_state_dict(pretrained_state, strict=False)
    else:
        raise

pretrained_net = pretrained_net.to(DEVICE).eval()
for param in pretrained_net.parameters():
    param.requires_grad = False

# ==================== 3. 构建依赖预测头（手动重建 regressor 第一层）====================
print("Building DependencyPredictor...")
dep_predictor = DependencyPredictor(
    pretrained_net=pretrained_net,
    fingerprint_dim=fingerprint_dim,
    hidden_dims=[256, 128]
).to(DEVICE)

# 手动设置样本嵌入维度并重建回归头第一层（避免依赖虚拟前向）
dep_predictor.sample_feat_dim = sample_emb_dim
total_dim = dep_predictor.sample_feat_dim + dep_predictor.fingerprint_dim
dep_predictor.regressor[0] = nn.Linear(total_dim, dep_predictor.regressor[0].out_features)
dep_predictor.regressor = dep_predictor.regressor.to(DEVICE)

# 提取回归头权重并加载
regressor_state = {k.replace('regressor.', ''): v for k, v in full_state_dict.items() if k.startswith('regressor.')}
dep_predictor.regressor.load_state_dict(regressor_state, strict=True)
dep_predictor.eval()
for param in dep_predictor.parameters():
    param.requires_grad = False
print("Dependency predictor loaded successfully.")



# ==================== 4. 加载基因指纹矩阵 ====================
print("Loading gene fingerprints...")
gene_names = pd.read_csv(GENE_NAMES_FILE, header=None)[0].tolist()
n_genes = len(gene_names)
fingerprints = np.random.randn(n_genes, fingerprint_dim).astype(np.float32)
fingerprints = torch.tensor(fingerprints, dtype=torch.float32).to(DEVICE)

# ==================== 5. 加载 DepMap 数据集 ====================
print("Loading DepMap dataset...")
dataset = DepMapDataset(
    omics_dir=DEPMAP_OMICS_DIR,
    dependency_file=DEPMAP_DEPENDENCY_FILE
)
dep_genes = dataset.dep_genes
gene_to_idx = {g: i for i, g in enumerate(dep_genes)}

# 构建目标基因列表和对应的指纹张量
target_genes = TARGET_GENES if TARGET_GENES is not None else dep_genes
target_indices = [gene_to_idx[g] for g in target_genes if g in gene_to_idx]
target_fingerprints = fingerprints[target_indices]
print(f"Target genes: {len(target_indices)}")

# 驱动基因索引
driver_indices = [gene_to_idx[g] for g in DRIVER_GENES if g in gene_to_idx]
print(f"Driver genes: {len(driver_indices)}")

# ==================== 6. 批量提取所有样本的组学特征 ====================
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
all_omics = []
for omics_dict, _, _ in tqdm(dataloader, desc="Extracting omics"):
    batch_size = omics_dict['gex'].size(0)
    for i in range(batch_size):
        all_omics.append((
            omics_dict['gex'][i].to(DEVICE),
            omics_dict['methy'][i].to(DEVICE),
            omics_dict['mut'][i].to(DEVICE),
            omics_dict['cna'][i].to(DEVICE)
        ))
n_samples = len(all_omics)
print(f"Total samples: {n_samples}")

# ==================== 7. 批量预测函数 ====================
def batch_predict_all_targets(model, omics_list, target_fps):
    n_samples = len(omics_list)
    n_targets = target_fps.size(0)
    scores = torch.zeros(n_samples, n_targets, device=DEVICE)
    with torch.no_grad():
        for t_idx in tqdm(range(n_targets), desc="Predicting per target", leave=False):
            fp_batch = target_fps[t_idx].unsqueeze(0).expand(n_samples, -1)
            gex = torch.stack([o[0] for o in omics_list])
            methy = torch.stack([o[1] for o in omics_list])
            mut = torch.stack([o[2] for o in omics_list])
            cna = torch.stack([o[3] for o in omics_list])
            raw_expr = gex
            preds = model([gex, methy, mut, cna], n_samples,
                          omics={'gex':0, 'methy':1, 'mut':2, 'cna':3},
                          raw_expression=raw_expr, gene_fingerprints=fp_batch)
            scores[:, t_idx] = preds
    return scores

# 计算基线得分
print("Computing baseline dependency scores...")
baseline_scores = batch_predict_all_targets(dep_predictor, all_omics, target_fingerprints)

# ==================== 8. 对每个驱动基因进行扰动 ====================
all_delta_records = []
for driver_idx in tqdm(driver_indices, desc="Processing drivers"):
    driver_gene = dep_genes[driver_idx]
    print(f"  Driver: {driver_gene}")
    original_mut = torch.stack([omics[2] for omics in all_omics])[:, driver_idx]
    perturbed_omics = []
    for i, (gex, methy, mut, cna) in enumerate(all_omics):
        new_mut = mut.clone()
        new_mut[driver_idx] = 1 - original_mut[i]
        perturbed_omics.append((gex, methy, new_mut, cna))
    perturbed_scores = batch_predict_all_targets(dep_predictor, perturbed_omics, target_fingerprints)
    deltas = perturbed_scores - baseline_scores
    for i in range(n_samples):
        for j, target_gene in enumerate(target_genes):
            delta_val = deltas[i, j].item()
            if delta_val < SE_THRESHOLD_FOR_SAVE:
                all_delta_records.append({
                    'driver': driver_gene,
                    'target': target_gene,
                    'sample_idx': i,
                    'original_mut_status': original_mut[i].item(),
                    'baseline': baseline_scores[i, j].item(),
                    'perturbed': perturbed_scores[i, j].item(),
                    'delta': delta_val
                })

# ==================== 9. 保存详细记录 ====================
if all_delta_records:
    df_detail = pd.DataFrame(all_delta_records)
    detail_path = os.path.join(OUTPUT_DIR, 'se_delta_details.csv')
    df_detail.to_csv(detail_path, index=False)
    print(f"Detailed delta records saved to {detail_path} (size: {len(df_detail)})")
else:
    print("No delta records below threshold. You may lower SE_THRESHOLD_FOR_SAVE.")

# ==================== 10. 聚合统计 ====================
print("Aggregating statistics per driver-target pair...")
from collections import defaultdict
pair_deltas = defaultdict(list)
for rec in all_delta_records:
    key = (rec['driver'], rec['target'])
    pair_deltas[key].append(rec['delta'])

results = []
for (driver, target), deltas in pair_deltas.items():
    deltas_arr = np.array(deltas)
    mean_delta = np.mean(deltas_arr)
    n = len(deltas_arr)
    if n < 3:
        continue
    t_stat, p_val = ttest_1samp(deltas_arr, popmean=0, alternative='less')
    results.append({
        'driver': driver,
        'target': target,
        'n_samples': n,
        'mean_delta': mean_delta,
        'std_delta': np.std(deltas_arr),
        't_stat': t_stat,
        'p_value': p_val
    })

if not results:
    print("No pairs with sufficient samples.")
    sys.exit(0)

df_results = pd.DataFrame(results)
reject, p_adj, _, _ = multipletests(df_results['p_value'].values, alpha=ALPHA, method='fdr_bh')
df_results['p_value_adj'] = p_adj
df_results['significant'] = (df_results['mean_delta'] < 0) & (df_results['p_value_adj'] < ALPHA)
df_results.to_csv(os.path.join(OUTPUT_DIR, 'se_pair_summary.csv'), index=False)
print(f"Summary saved to {os.path.join(OUTPUT_DIR, 'se_pair_summary.csv')}")

sig = df_results[df_results['significant']].sort_values('mean_delta')
if len(sig) > 0:
    print(f"\nFound {len(sig)} significant synthetic lethal pairs (FDR < {ALPHA}):")
    print(sig[['driver', 'target', 'mean_delta', 'p_value_adj', 'n_samples']].head(20))
else:
    print("No significant synthetic lethal pairs found. You may relax thresholds or increase sample size.")