# analysis/utils.py
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

def to_device(data, device):
    """将数据移到指定设备"""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    else:
        return data

def get_sample_ids(omics_data, default_prefix='sample'):
    """获取样本ID"""
    if 'sample_id' in omics_data:
        return omics_data['sample_id']
    elif hasattr(omics_data, 'get') and 'sample_id' in omics_data.keys():
        return omics_data['sample_id']
    else:
        return [f"{default_prefix}_{i}" for i in range(omics_data.get('gex', torch.zeros(1)).size(0))]

def save_result(df, filename, index=False):
    """保存结果到CSV"""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    df.to_csv(filename, index=index)
    print(f"Saved: {filename}")

def load_model(model_class, model_path, **kwargs):
    """加载模型"""
    model = model_class(**kwargs)
    state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict, strict=False)
    return model