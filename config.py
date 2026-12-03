# config.py (放在项目根目录)
import os

# ============================================================
# 项目根目录（由 run_analysis.py 设置，或自动推断）
# ============================================================
PROJECT_ROOT = os.environ.get('PROJECT_ROOT')
if PROJECT_ROOT is None:
    # 如果未设置环境变量，则自动推断（用于独立运行时）
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 目录路径
# ============================================================
DATA_DIR = os.path.join(PROJECT_ROOT, 'TCGA_PanCancer_Dataset')
RESULT_DIR = os.path.join(PROJECT_ROOT, 'result')
MODEL_DIR = os.path.join(RESULT_DIR, 'model', 'model_dict')
INDEX_DIR = os.path.join(PROJECT_ROOT, 'data', 'TCGA_PanCancer_Data')
print(PROJECT_ROOT)
# ============================================================
# 数据文件路径
# ============================================================
GENE_NAMES_FILE = os.path.join(DATA_DIR, 'gene_names.csv')
EXPRESSION_FILE = os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_Expression_230109.csv')
METHYLATION_FILE = os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_Methylation_230109.csv')
MUTATION_FILE = os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_Mutation_230109.csv')
CNA_FILE = os.path.join(DATA_DIR, 'TCGA_PanCancerAtlas_CNA_230109.csv')
CLINICAL_FILE = os.path.join(DATA_DIR, 'TCGA_PanCaner_Cinical_Info_230109.csv')
TRAIN_INDEX_PATH = os.path.join(INDEX_DIR, 'train_data.csv')
TEST_INDEX_PATH = os.path.join(INDEX_DIR, 'test_data.csv')

# ============================================================
# 模型文件路径
# ============================================================
# 优先使用 best 模型，如果不存在则使用 dim64
PRETRAIN_MODEL_PATH = os.path.join(MODEL_DIR, 'TCGA_pancancer_pretrain_model_fold0_best.pt')
if not os.path.exists(PRETRAIN_MODEL_PATH):
    PRETRAIN_MODEL_PATH = os.path.join(MODEL_DIR, 'TCGA_pancancer_pretrain_model_fold0_dim64.pt')

# ============================================================
# 其他常量
# ============================================================
OMICS_DICT = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
OMICS_DATA_TYPE = ['gaussian', 'gaussian', 'gaussian', 'gaussian']

OMICS_FILES = [EXPRESSION_FILE, METHYLATION_FILE, MUTATION_FILE, CNA_FILE]
OMICS_TYPES = ['gex', 'methy', 'mut', 'cna']

# 设备
import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# 路径检查函数
# ============================================================
def check_paths():
    """检查所有关键文件是否存在"""
    files = {
        'expression': EXPRESSION_FILE,
        'methylation': METHYLATION_FILE,
        'mutation': MUTATION_FILE,
        'cna': CNA_FILE,
        'clinical': CLINICAL_FILE,
        'train_index': TRAIN_INDEX_PATH,
        'gene_names': GENE_NAMES_FILE,
        'model': PRETRAIN_MODEL_PATH,
    }
    all_ok = True
    for name, path in files.items():
        if not os.path.exists(path):
            print(f"[WARN] {name} not found: {path}")
            all_ok = False
        else:
            print(f"[OK] {name}: {path}")
    return all_ok