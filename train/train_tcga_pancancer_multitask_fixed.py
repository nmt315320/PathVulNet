import os
from pathlib import Path
from pathlib import Path
import sys
import json
from typing import Any
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
import torch
import torch.nn as nn
from dataset.dataset import CancerDataset
from dataset.depmap_dataset import DepMapDataset
from model.Transformed_model_fixed import DependencyPredictor
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr
from model.Transformed_model_fixed import TransformedDownStreamPredictor, dfs_freeze, un_dfs_freeze, TransformedNet
import random
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import time
from tqdm import tqdm
from util.loss_function import cox_loss
from lifelines.utils import concordance_index
from train.LogME import LogME
import pickle
import torch.multiprocessing as mp
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from captum.attr import IntegratedGradients

from model.pathway_utils_ import (
    load_pathway_gene_map,
    load_pathway_names,
    get_pathway_attention_bias,
    build_pathway_hierarchy_mask,
)

# ---------- 全局设备 ----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

logme = LogME(regression=False)

with open('../TCGA_PanCancer_Dataset/gene_names.csv', 'r') as f:
    gene_names = [line.strip() for line in f]

# 加载通路映射
pathway_gmt = '../TCGA_PanCancer_Dataset/Reactome_2024.gmt'
pathway_gene_map = load_pathway_gene_map(pathway_gmt, gene_names)

pathway_relation_file = '../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt'
pathway_ids = list(pathway_gene_map.keys())
pathway_attention_bias = get_pathway_attention_bias(
    pathway_relation_file,
    pathway_ids,
    species_prefix='R-HSA',
    max_hops=3,
    scale=1.0,
    decay=1.0,
    unrelated_bias=-1.0,
)
pathway_hierarchy_mask = build_pathway_hierarchy_mask(
    pathway_ids,
    pathway_relation_file,
    species_prefix='R-HSA',
    max_hops=2,
)
pathway_names = load_pathway_names(pathway_gmt)

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def get_contrast_weight(epoch, total_epochs, warmup_epochs=10, target_weight=0.1, schedule='warmup'):
    if schedule == 'constant':
        return target_weight
    elif schedule == 'warmup':
        if epoch < warmup_epochs:
            return target_weight * (epoch / warmup_epochs)
        else:
            return target_weight
    elif schedule == 'cosine':
        import math
        return target_weight * (1 + math.cos(math.pi * epoch / total_epochs)) / 2
    else:
        return target_weight

def set_seed(seed):
    import os
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark = False

def _average_attention(attention_layers):
    """
    Average valid pathway-attention tensors.

    attention_layers may contain None because the lightweight pathway
    refinement layer does not necessarily return attention weights.
    """

    if attention_layers is None:
        return None

    # 有时传入的是单个 Tensor，而不是 list
    if torch.is_tensor(attention_layers):
        attention_layers = [attention_layers]

    valid_attention = []

    for layer_attention in attention_layers:

        if layer_attention is None:
            continue

        if not torch.is_tensor(layer_attention):
            continue

        # [batch, heads, pathway, pathway]
        if layer_attention.ndim == 4:
            layer_attention = layer_attention.mean(dim=1)

        # [batch, pathway, pathway]
        elif layer_attention.ndim == 3:
            pass

        else:
            continue

        valid_attention.append(layer_attention)

    if len(valid_attention) == 0:
        return None

    return torch.stack(
        valid_attention,
        dim=0
    ).mean(dim=0)

@torch.no_grad()
def export_pretraining_results(
        dataloader,
        model,
        fold,
        epoch,
        output_root='../result/pretrain_pathway_results',
        top_genes_per_pathway=10):
    model.eval()
    output_dir = os.path.join(output_root, f'fold{fold}_best_epoch{epoch}')
    os.makedirs(output_dir, exist_ok=True)
    status = {
        'export_started': True,
        'fold': int(fold),
        'epoch': int(epoch),
        'use_pathway_prior': bool(getattr(model, 'use_pathway_prior', False)),
        'has_pathway_encoder': getattr(model, 'pathway_encoder', None) is not None,
        'batches_seen': 0,
        'pathway_batches_exported': 0,
        'warnings': [],
    }
    with open(os.path.join(output_dir, 'export_status.json'), 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)

    all_embeddings = []
    all_labels = []
    modal_embeddings_by_index = None
    all_sample_weights = []
    all_pathway_embeddings = []
    attention_sum = None
    attention_count = 0
    top_gene_rows = []
    sample_offset = 0

    for data in tqdm(dataloader, desc='export pretrain pathway results'):
        status['batches_seen'] += 1
        os_event, os_time, omics_data, cancer_label = data
        # 数据移到 device
        os_event = os_event.to(device)
        os_time = os_time.to(device)
        for key in omics_data.keys():
            omics_data[key] = omics_data[key].to(device)
        cancer_label = cancer_label.to(device)

        input_x = [omics_data[key] for key in omics_data.keys()]
        raw_expression = omics_data['gex']
        cancer_label = cancer_label.reshape(-1).cpu()

        embedding, modal_embeddings = model.get_embedding(
            input_x,
            raw_expression.shape[0],
            omics,
            raw_expression=raw_expression,
            return_modalities=True,
        )
        all_embeddings.append(embedding.detach().cpu())
        all_labels.append(cancer_label)

        if modal_embeddings_by_index is None:
            modal_embeddings_by_index = [[] for _ in range(len(modal_embeddings))]
        for modal_index, modal_embedding in enumerate(modal_embeddings):
            modal_embeddings_by_index[modal_index].append(modal_embedding.detach().cpu())

        if not hasattr(model, 'get_pathway_details'):
            if 'model has no get_pathway_details()' not in status['warnings']:
                status['warnings'].append('model has no get_pathway_details()')
            continue
        details = model.get_pathway_details(raw_expression)
        if details is None:
            if 'pathway details are None; check use_pathway_prior and pathway_gene_map' not in status['warnings']:
                status['warnings'].append(
                    'pathway details are None; check use_pathway_prior=True, non-empty pathway_gene_map, and raw_expression shape'
                )
            continue
        status['pathway_batches_exported'] += 1

        weights = details['sample_pathway_weights'].detach().cpu()
        pathway_emb = details['pathway_embeddings'].detach().cpu()
        all_sample_weights.append(weights)
        all_pathway_embeddings.append(pathway_emb)

        if details.get('pathway_attention') is not None:

            batch_attention = _average_attention( details.get("pathway_attention"))  

        else:
            batch_attention = None
        if batch_attention is not None:

            batch_attention = batch_attention.detach().cpu()

            batch_sum = batch_attention.sum(dim=0)

            if attention_sum is None:
                  attention_sum = batch_sum
            else:
                  attention_sum += batch_sum

            attention_count += batch_attention.shape[0]

        for pathway_id, gene_weight in details['gene_weights'].items():
            gene_indices = model.pathway_encoder.pathway_aggregator.pathway_gene_map[pathway_id]
            k = min(top_genes_per_pathway, gene_weight.shape[1])
            top_values, top_positions = torch.topk(gene_weight.detach().cpu(), k=k, dim=1)
            for local_sample in range(gene_weight.shape[0]):
                sample_id = sample_offset + local_sample
                for rank in range(k):
                    position = int(top_positions[local_sample, rank])
                    expression_index = int(gene_indices[position])
                    top_gene_rows.append({
                        'sample_id': sample_id,
                        'pathway_id': pathway_id,
                        'gene_index': expression_index,
                        'gene_name': gene_names[expression_index],
                        'rank': rank + 1,
                        'weight': float(top_values[local_sample, rank]),
                    })
        sample_offset += raw_expression.shape[0]

    if not all_embeddings:
        status['warnings'].append('no batches were exported from dataloader')
        status['export_completed'] = False
        with open(os.path.join(output_dir, 'export_status.json'), 'w', encoding='utf-8') as f:
            json.dump(status, f, ensure_ascii=False, indent=2)
        raise RuntimeError('No pretraining batches were exported. Check that the validation dataloader is non-empty.')

    embeddings = torch.cat(all_embeddings, dim=0)
    labels = torch.cat(all_labels, dim=0)
    torch.save(embeddings, os.path.join(output_dir, 'joint_embeddings.pt'))
    pd.DataFrame({'sample_id': range(len(labels)), 'cancer_label': labels.numpy()}).to_csv(
        os.path.join(output_dir, 'sample_labels.csv'), index=False)

    if modal_embeddings_by_index is not None:
        for modal_index, chunks in enumerate(modal_embeddings_by_index):
            torch.save(torch.cat(chunks, dim=0),
                       os.path.join(output_dir, f'modal_{modal_index}_embeddings.pt'))

    if all_sample_weights:
        sample_weights = torch.cat(all_sample_weights, dim=0)
        pathway_embeddings = torch.cat(all_pathway_embeddings, dim=0)
        torch.save(sample_weights, os.path.join(output_dir, 'sample_pathway_weights.pt'))
        torch.save(pathway_embeddings, os.path.join(output_dir, 'pathway_embeddings.pt'))
        pd.DataFrame(sample_weights.numpy(), columns=pathway_ids).to_csv(
            os.path.join(output_dir, 'sample_pathway_weights.csv'), index_label='sample_id')

        pathway_summary = pd.DataFrame({
            'pathway_id': pathway_ids,
            'pathway_name': [pathway_names.get(pid, pid) for pid in pathway_ids],
            'mean_weight': sample_weights.mean(dim=0).numpy(),
            'std_weight': sample_weights.std(dim=0).numpy(),
        }).sort_values('mean_weight', ascending=False)
        pathway_summary.to_csv(os.path.join(output_dir, 'pathway_weight_summary.csv'), index=False)

    if attention_sum is not None and attention_count > 0:

       mean_attention = attention_sum / attention_count

       torch.save(mean_attention,os.path.join(output_dir,'mean_pathway_attention.pt'  )    )

       pd.DataFrame(mean_attention.numpy(),index=pathway_ids,columns=pathway_ids).to_csv(os.path.join(
            output_dir,
            'mean_pathway_attention.csv' )    )

    else:

      print('No valid pathway-to-pathway attention was returned; '
        'skip mean pathway attention export.'    )

    top_gene_columns = [
        'sample_id', 'pathway_id', 'gene_index', 'gene_name', 'rank', 'weight'
    ]
    pd.DataFrame(top_gene_rows, columns=top_gene_columns).to_csv(
        os.path.join(output_dir, 'pathway_top_gene_weights.csv'), index=False)
    if not top_gene_rows:
        status['warnings'].append(
            'no pathway gene weights were exported; verify pathway encoder and return_details=True'
        )

    metadata = {
        'fold': fold,
        'best_epoch': epoch,
        'num_samples': int(embeddings.shape[0]),
        'embedding_dim': int(embeddings.shape[1]),
        'num_pathways': len(pathway_ids),
    }
    pd.DataFrame([metadata]).to_csv(os.path.join(output_dir, 'export_metadata.csv'), index=False)
    status['num_samples'] = int(embeddings.shape[0])
    status['num_top_gene_rows'] = int(len(top_gene_rows))
    status['export_completed'] = True
    with open(os.path.join(output_dir, 'export_status.json'), 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)
    print(f'Pretraining pathway results saved to: {output_dir}')
    return output_dir

set_seed(66)

omics_files = [
    '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Expression_230109.csv',
    '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv',
    '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Mutation_230109.csv',
    '../TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_CNA_230109.csv'
]

clinical_file = '../TCGA_PanCancer_Dataset/TCGA_PanCaner_Cinical_Info_230109.csv'

train_index_path = '../data/TCGA_PanCancer_Data/train_data.csv'
test_index_path = '../data/TCGA_PanCancer_Data/test_data.csv'

omics_data_type = ['gaussian', 'gaussian', 'gaussian', 'gaussian']
omics = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
incomplete_omics = {'gex': 0, 'methy': 1}

CLASSIFICATION_KEYS = ['gex', 'methy', 'cna']
CLASSIFICATION_OMICS = {'gex': 0, 'methy': 1, 'cna': 3}

def compute_ig_for_samples(model, dataloader, device, num_samples=10):
    ig = IntegratedGradients(model)
    attributions = []
    sample_ids = []
    for i, data in enumerate(dataloader):
        if i >= num_samples:
            break
        os_event, os_time, omics_data, cancer_label = data
        # 数据移到 device
        os_event = os_event.to(device)
        os_time = os_time.to(device)
        for key in omics_data.keys():
            omics_data[key] = omics_data[key].to(device)
        cancer_label = cancer_label.to(device)

        input_x = [omics_data[key] for key in ['gex', 'methy', 'cna']]
        input_tensor = torch.cat(input_x, dim=1)
        input_tensor.requires_grad = True
        output = model(input_x, os_event.size(0), {'gex':0, 'methy':1, 'cna':3})
        pred_class = output.argmax(dim=1)
        attr = ig.attribute(input_tensor, target=pred_class, n_steps=50)
        attributions.append(attr.cpu())
        sample_ids.append(omics_data.get('sample_id', i))
    torch.save(attributions, '../result/model/attributions/test_ig_attributions.pt')

def train_pretrain(train_dataloader, model, epoch, cancer, optimizer, dsc_optimizer, fold, pretrain_omics, contrast_weight=0.1):
    model.train()
    print(f'-----start epoch {epoch} training-----')
    total_modal_contrast_loss = 0
    total_loss = 0
    total_self_elbo = 0
    total_cross_elbo = 0
    total_cross_infer_loss = 0
    total_dsc_loss = 0
    total_ad_loss = 0
    total_cross_infer_dsc_loss = 0
    Loss = []
    pancancer_embedding = torch.Tensor([]).to(device)
    all_label = torch.Tensor([]).to(device)
    all_modal_embeddings = []
    with tqdm(train_dataloader, unit='batch') as tepoch:
        print(tepoch)
        for batch, data in enumerate(tepoch):
            tepoch.set_description(f" Epoch {epoch}: ")
            os_event, os_time, omics_data, cancer_label = data
            # 移到 device
            os_event = os_event.to(device)
            os_time = os_time.to(device)
            for key in omics_data.keys():
                omics_data[key] = omics_data[key].to(device)
            cancer_label = cancer_label.squeeze().to(device)

            all_label = torch.concat((all_label, cancer_label), dim=0)

            input_x = [omics_data[key] for key in omics_data.keys()]
            un_dfs_freeze(model.discriminator)
            un_dfs_freeze(model.infer_discriminator)
            cross_infer_dsc_loss, dsc_loss = model.compute_dsc_loss(input_x, os_event.size(0), pretrain_omics)
            ad_loss = cross_infer_dsc_loss + dsc_loss
            total_ad_loss += dsc_loss.item()

            dsc_optimizer.zero_grad()
            ad_loss.backward()
            dsc_optimizer.step()

            dfs_freeze(model.discriminator)
            dfs_freeze(model.infer_discriminator)
            raw_expression = omics_data['gex']
            loss, self_elbo, cross_elbo, cross_infer_loss, dsc_loss = model.compute_generate_loss(
                input_x, os_event.size(0), pretrain_omics)

            total_self_elbo += self_elbo.item()
            total_cross_elbo += cross_elbo.item()
            total_cross_infer_loss += cross_infer_loss.item()
            multi_embedding, modal_embeddings, attn_weights = model.get_embedding(
                input_x, os_event.size(0), pretrain_omics,
                raw_expression=raw_expression, return_modalities=True, return_attention=True
            )

            modal_contrast_loss = model.modal_contrastive_loss(modal_embeddings, temperature=0.1)
            total_modal_contrast_loss += modal_contrast_loss.item()
            loss = loss + contrast_weight * modal_contrast_loss
            batch_modal_emb = torch.cat(modal_embeddings, dim=1)
            all_modal_embeddings.append(modal_embeddings)
            pancancer_embedding = torch.concat((pancancer_embedding, multi_embedding), dim=0)
            contrastive_loss = model.contrastive_loss(multi_embedding, cancer_label)
            loss += contrastive_loss
            total_dsc_loss += dsc_loss.item()
            total_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tepoch.set_postfix(loss=loss.item(), self_elbo_loss=self_elbo.item(), cross_elbo_loss=cross_elbo.item(),
                               cross_infer_loss=cross_infer_loss.item(), dsc_loss=dsc_loss.item(),modal_contrast=modal_contrast_loss.item())

        print('total loss: ', total_loss / len(train_dataloader))
        Loss.append(total_loss / len(train_dataloader))
        print('self elbo loss: ', total_self_elbo / len(train_dataloader))
        Loss.append(total_self_elbo / len(train_dataloader))
        print('cross elbo loss: ', total_cross_elbo / len(train_dataloader))
        Loss.append(total_cross_elbo / len(train_dataloader))
        print('cross infer loss: ', total_cross_infer_loss / len(train_dataloader))
        Loss.append(total_cross_infer_loss / len(train_dataloader))
        print('ad loss', total_ad_loss / len(train_dataloader))
        print('dsc loss', total_dsc_loss / len(train_dataloader))
        Loss.append(total_dsc_loss / len(train_dataloader))

        pretrain_score = logme.fit(pancancer_embedding.detach().cpu().numpy(), all_label.cpu().numpy())
        print('pretrain score:', pretrain_score)
        os.makedirs('../result/model/embeddings', exist_ok=True)
        torch.save(pancancer_embedding.cpu(),
                   f'../result/model/embeddings/train_pancancer_embedding_fold{fold}_epoch{epoch}.pt')
        torch.save(all_label.cpu(), f'../result/model/embeddings/train_labels_fold{fold}_epoch{epoch}.pt')
        return Loss, pretrain_score

def val_pretrain(test_dataloader, model, epoch, cancer, fold, pretrain_omics):
    model.eval()
    print(f'-----start epoch {epoch} val-----')
    total_loss = 0
    total_self_elbo = 0
    total_cross_elbo = 0
    total_cross_infer_loss = 0
    total_dsc_loss = 0
    total_cross_infer_dsc_loss = 0
    total_modal_contrast_loss = 0
    Loss = []
    pancancer_embedding = torch.Tensor([]).to(device)
    all_label = torch.Tensor([]).to(device)
    with torch.no_grad():
        with tqdm(test_dataloader, unit='batch') as tepoch:
            for batch, data in enumerate(tepoch):
                tepoch.set_description(f" Epoch {epoch}: ")
                os_event, os_time, omics_data, cancer_label = data
                os_event = os_event.to(device)
                os_time = os_time.to(device)
                for key in omics_data.keys():
                    omics_data[key] = omics_data[key].to(device)
                cancer_label = cancer_label.squeeze().to(device)
                all_label = torch.concat((all_label, cancer_label), dim=0)
                input_x = [omics_data[key] for key in omics_data.keys()]

                cross_infer_dsc_loss, dsc_loss = model.compute_dsc_loss(input_x, os_event.size(0), pretrain_omics)
                total_cross_infer_dsc_loss += cross_infer_dsc_loss.item()

                raw_expression = omics_data['gex']
                loss, self_elbo, cross_elbo, cross_infer_loss, dsc_loss = model.compute_generate_loss(
                    input_x, os_event.size(0), pretrain_omics
                )
                multi_embedding, modal_embeddings = model.get_embedding(
                    input_x, os_event.size(0), pretrain_omics,
                    raw_expression=raw_expression, return_modalities=True
                )
                modal_contrast_loss = model.modal_contrastive_loss(modal_embeddings, temperature=0.1)
                total_modal_contrast_loss += modal_contrast_loss.item()

                pancancer_embedding = torch.concat((pancancer_embedding, multi_embedding), dim=0)
                total_self_elbo += self_elbo.item()
                total_cross_elbo += cross_elbo.item()
                total_cross_infer_loss += cross_infer_loss.item()
                total_dsc_loss += dsc_loss.item()
                total_loss += loss.item()
                tepoch.set_postfix(loss=loss.item(), self_elbo_loss=self_elbo.item(),
                                   cross_elbo_loss=cross_elbo.item(),
                                   cross_infer_loss=cross_infer_loss.item(),
                                   dsc_loss=dsc_loss.item(),
                                   modal_contrast=modal_contrast_loss.item())

            print('test total loss: ', total_loss / len(test_dataloader))
            print('test self elbo loss: ', total_self_elbo / len(test_dataloader))
            print('test cross elbo loss: ', total_cross_elbo / len(test_dataloader))
            print('test cross infer loss: ', total_cross_infer_loss / len(test_dataloader))
            print('test ad loss', total_cross_infer_dsc_loss / len(test_dataloader))
            print('test dsc loss', total_dsc_loss / len(test_dataloader))
            print('test modal contrast loss: ', total_modal_contrast_loss / len(test_dataloader))
            Loss.append(total_dsc_loss / len(test_dataloader))
            torch.save(pancancer_embedding.cpu(),
                       f'../result/model/model_dict/TCGA_pancancer_multi_test_embedding_fold{fold}_epoch{epoch}.pt')
            torch.save(all_label.cpu(),
                       f'../result/model/model_dict/TCGA_pancancer_test_fold{fold}_epoch{epoch}_all_label.pt')

            pretrain_score = logme.fit(pancancer_embedding.detach().cpu().numpy(), all_label.cpu().numpy())
            print('pretrain score:', pretrain_score)
    return Loss

def TCGA_Dataset_pretrain(fold, epochs, device_id, cancer_types=None,
                          use_moe=False, num_experts=3, expert_hidden_dim=128,
                          use_pathway_prior=False, pathway_gene_map=None,
                          contrast_weight_schedule='warmup', contrast_target_weight=0.1, contrast_warmup_epochs=10,
                          lr=1e-4, weight_decay=1e-5, patience=5):
    train_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, train_index_path,
                                  fold + 1)
    test_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, test_index_path, fold + 1)

    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=64)

    model = TransformedNet(modal_num=4,
                           modal_dim=[6016, 6617, 4539, 7460],
                           latent_dim=64,
                           encoder_hidden_dims=[2048, 512],
                           decoder_hidden_dims=[512, 2048],
                           omics_data_type=omics_data_type,
                           kl_loss_weight=0.01,
                           transformer_layers=2,
                           transformer_heads=8,
                           transformer_dim=512,
                           use_moe=use_moe,
                           num_experts=num_experts,
                           expert_hidden_dim=expert_hidden_dim,
                           use_pathway_prior=use_pathway_prior,
                           pathway_gene_map=pathway_gene_map,
                           pathway_attention_bias=pathway_attention_bias,
                           pathway_hierarchy_mask=pathway_hierarchy_mask,
                           loss_weight_self=1.0,
                           loss_weight_cross=0.1,
                           loss_weight_infer=0.1,
                           loss_weight_adv=0.01)
    model = model.to(device)
    print(len(train_dataset))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    dsc_parameters = list(model.discriminator.parameters()) + list(model.infer_discriminator.parameters())
    dsc_optimizer = torch.optim.Adam(dsc_parameters, lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    early_stopping = EarlyStopping(patience=patience, min_delta=0.001)

    Loss_list = []
    test_Loss_list = []
    pretrain_score_list = []
    best_val_loss = float('inf')
    best_epoch = -1
    final_epoch = -1
    history_rows = []

    for epoch in range(epochs):
        contrast_weight = get_contrast_weight(epoch, epochs,
                                              warmup_epochs=contrast_warmup_epochs,
                                              target_weight=contrast_target_weight,
                                              schedule=contrast_weight_schedule)
        start_time = time.time()
        train_loss, pretrain_score = train_pretrain(train_dataloader, model, epoch, 'PanCancer',
                                                    optimizer, dsc_optimizer, fold, omics,
                                                    contrast_weight=contrast_weight)
        Loss_list.append(train_loss)
        pretrain_score_list.append(pretrain_score)

        val_loss_list = val_pretrain(test_dataloader, model, epoch, 'PanCancer', fold, omics)
        val_loss = val_loss_list[-1] if isinstance(val_loss_list, list) else val_loss_list
        test_Loss_list.append(val_loss_list)
        history_rows.append({
            'epoch': epoch,
            'train_total_loss': float(train_loss[0]) if isinstance(train_loss, (list, tuple)) else float(train_loss),
            'validation_loss': float(val_loss),
            'pretrain_score': float(pretrain_score),
            'learning_rate': float(optimizer.param_groups[0]['lr']),
            'contrast_weight': float(contrast_weight),
        })
        pd.DataFrame(history_rows).to_csv(
            f'../result/pretrain_history_fold{fold}.csv', index=False)

        scheduler.step(val_loss)
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"Early stopping at epoch {epoch}")
            final_epoch = epoch
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{fold}_best.pt')

        print(f'fold{fold} time used: ', time.time() - start_time)

    best_model_path = f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{fold}_best.pt'
    export_epoch = best_epoch if best_epoch >= 0 else max(final_epoch, epochs - 1)
    if best_epoch >= 0 and os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device), strict=False)
    else:
        print('Warning: best checkpoint was not found; exporting results from the current final model.')

    export_pretraining_results(
        test_dataloader,
        model,
        fold=fold,
        epoch=export_epoch,
    )

    model_dict = model.state_dict()
    Loss_list = torch.Tensor(Loss_list)
    test_Loss_list = torch.Tensor(test_Loss_list)
    pretrain_score_list = pd.DataFrame(pretrain_score_list, columns=['pretrain_score'])
    pretrain_score_list.to_csv(f'../result/pretrain_score_list_fold{fold}.csv')
    torch.save(test_Loss_list.cpu(), f'../result/model/model_dict/TCGA_pancancer_pretrain_test_loss_fold{fold}.pt')
    torch.save(Loss_list.cpu(), f'../result/model/model_dict/TCGA_pancancer_pretrain_train_loss_fold{fold}.pt')
    torch.save(model_dict, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{fold}_dim64.pt')

def _unwrap_model_output(output):
    if isinstance(output, dict):
        for key in ('risk_score', 'prediction', 'output'):
            if key in output:
                return output[key]
        raise KeyError(f'Unsupported model output keys: {list(output.keys())}')
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def train_survival(train_dataloader, model, epoch, cancer, fold, optimizer, omics, contrast_weight=0.1):
    """One optimizer update per batch: Cox loss + optional modal contrastive loss."""
    model.train()
    model_device = next(model.parameters()).device
    total_loss = 0.0
    all_risk, all_event, all_time = [], [], []

    with tqdm(train_dataloader, unit='batch') as tepoch:
        for data in tepoch:
            tepoch.set_description(f'Epoch {epoch}')
            os_event, os_time, omics_data, _ = data
            os_event = os_event.to(model_device).float().reshape(-1)
            os_time = os_time.to(model_device).float().reshape(-1)
            omics_data = {k: v.to(model_device) for k, v in omics_data.items()}

            input_x = [omics_data[key] for key in omics_data.keys()]
            raw_expression = omics_data['gex']
            risk_score = _unwrap_model_output(
                model(input_x, os_event.shape[0], omics, raw_expression=raw_expression)
            ).float().reshape(-1)

            cox = cox_loss(os_time, os_event, risk_score)
            _, modal_embeddings = model.cross_encoders.get_embedding(
                input_x,
                os_event.shape[0],
                omics,
                raw_expression=raw_expression,
                return_modalities=True,
            )
            modal_contrast = model.cross_encoders.modal_contrastive_loss(
                modal_embeddings,
                temperature=0.1,
            )
            loss = cox + contrast_weight * modal_contrast

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item())
            all_risk.append(risk_score.detach().cpu())
            all_event.append(os_event.detach().cpu())
            all_time.append(os_time.detach().cpu())
            tepoch.set_postfix(
                loss=float(loss.item()),
                cox=float(cox.item()),
                modal_contrast=float(modal_contrast.item()),
            )

    risk = torch.cat(all_risk).numpy()
    event = torch.cat(all_event).numpy()
    event_time = torch.cat(all_time).numpy()
    train_c_index = concordance_index(event_time, -risk, event)
    print(f'{cancer} train loss: {total_loss / max(len(train_dataloader), 1):.6f}')
    print(f'{cancer} train C-index: {train_c_index:.6f}')
    return total_loss / max(len(train_dataloader), 1), train_c_index


@torch.no_grad()
def cal_c_index(dataloader, model, best_c_index, best_c_indices, omics):
    """Batch-size-independent C-index evaluation."""
    model.eval()
    model_device = next(model.parameters()).device
    all_risk, all_event, all_time = [], [], []

    for data in dataloader:
        os_event, os_time, omics_data, _ = data
        os_event = os_event.to(model_device).float().reshape(-1)
        os_time = os_time.to(model_device).float().reshape(-1)
        omics_data = {k: v.to(model_device) for k, v in omics_data.items()}
        input_x = [omics_data[key] for key in omics_data.keys()]
        raw_expression = omics_data.get('gex')

        risk = _unwrap_model_output(
            model(input_x, os_event.shape[0], omics, raw_expression=raw_expression)
        ).float().reshape(-1)
        all_risk.append(risk.cpu())
        all_event.append(os_event.cpu())
        all_time.append(os_time.cpu())

    risk = torch.cat(all_risk).numpy()
    event = torch.cat(all_event).numpy()
    event_time = torch.cat(all_time).numpy()
    current_c_index = concordance_index(event_time, -risk, event)

    if current_c_index > best_c_index:
        best_c_index = current_c_index
        best_c_indices = [current_c_index]

    print(f'test survival C-index: {current_c_index:.6f}')
    return best_c_indices, best_c_index


def TCGA_Dataset_survival_prediction(fold, epochs, cancer_types, pretrain_model_path, fixed, device_id,use_moe=False, num_experts=3, expert_hidden_dim=128,use_pathway_prior=True, pathway_gene_map=None,
                                     contrast_schedule='warmup', contrast_target_weight=0.1, contrast_warmup_epochs=10):
    pancancer_c_index = []
    for cancer in cancer_types:
        print(cancer)
        train_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, train_index_path,
                                      fold + 1, [cancer])
        test_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, test_index_path,
                                     fold + 1, [cancer])

        train_dataloader = DataLoader(train_dataset, batch_size=32, drop_last=True)
        test_dataloader = DataLoader(test_dataset, batch_size=1)
        task = {'output_dim': 1}
        model = TransformedDownStreamPredictor(modal_num=4,
        modal_dim=[6016, 6617, 4539, 7460],
        latent_dim=64,
        encoder_hidden_dim=[2048, 512],
        decoder_hidden_dim=[512, 2048],
        pretrain_model_path=pretrain_model_path,
        task=task,
        omics_data_type=omics_data_type,
        fixed=fixed,
        omics=omics,
        kl_loss_weight=0.01,
        use_moe=use_moe,
        num_experts=num_experts,
        expert_hidden_dim=expert_hidden_dim,
        use_pathway_prior=use_pathway_prior,
        pathway_gene_map=pathway_gene_map)
        model = model.to(device)
        param_groups = [
            {'params': model.cross_encoders.parameters(), 'lr': 0.00001},
            {'params': model.downstream_predictor.parameters(), 'lr': 0.00001},
        ]
        optimizer = torch.optim.Adam(param_groups)
        best_c_index = 0
        best_c_indices = []
        for epoch in range(epochs):
            start_time = time.time()
            contrast_weight = get_contrast_weight(epoch, epochs,
                                                  warmup_epochs=contrast_warmup_epochs,
                                                  target_weight=contrast_target_weight,
                                                  schedule=contrast_schedule)
            train_survival(train_dataloader, model, epoch, cancer, fold, optimizer, omics,
                           contrast_weight=contrast_weight)
            best_c_indices, best_c_index = cal_c_index(test_dataloader, model, best_c_index, best_c_indices, omics)
            print(f'{fold} time used: ', time.time() - start_time)
        best_c_indices.insert(0, cancer)
        pancancer_c_index.append(best_c_indices)

        del model
        del optimizer
        del train_dataloader
        del test_dataloader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pancancer_c_index = pd.DataFrame(pancancer_c_index,
                                     columns=['cancer', 'multiomics'])
    pancancer_c_index.to_csv(f'../result/all_pancancer_pretrain_cross_encoders_c_index_fold{fold}_all_omics.csv',
                             encoding='utf-8')

def train_classification(dataloader, model, epoch, cancer, fold, optimizer, omics, criterion, contrast_weight=0.1):
    total_loss = 0
    model.train()
    pancancer_embedding = torch.Tensor([]).to(device)
    with tqdm(dataloader, unit='batch') as tepoch:
        total_samples = 0
        all_labels = []
        all_predictions = []

        for batch, data in enumerate(tepoch):
            tepoch.set_description(f" Epoch {epoch}: ")
            os_event, os_time, omics_data, cancer_label = data
            os_event = os_event.to(device)
            os_time = os_time.to(device)
            for key in omics_data.keys():
                omics_data[key] = omics_data[key].to(device)
            cancer_label = cancer_label.squeeze().to(device)

            input_x = [omics_data[key] for key in omics_data.keys()]
            raw_expression = omics_data['gex']
            selected_x = [omics_data[key] for key in CLASSIFICATION_KEYS]
            classification_pred = model(selected_x, os_event.size(0), CLASSIFICATION_OMICS, raw_expression=raw_expression)
            _, labels_pred = torch.max(classification_pred, 1)
            pred_loss = criterion(classification_pred, cancer_label)
            _, modal_embeddings = model.cross_encoders.get_embedding(
                selected_x, os_event.size(0), CLASSIFICATION_OMICS,
                raw_expression=raw_expression, return_modalities=True)
            modal_contrast_loss = model.cross_encoders.modal_contrastive_loss(modal_embeddings, temperature=0.1)
            loss = pred_loss + contrast_weight * modal_contrast_loss
            total_loss += pred_loss.item()

            embedding_tensor = model.cross_encoders.get_embedding(
                selected_x, os_event.size(0), CLASSIFICATION_OMICS,
                raw_expression=raw_expression)
            pancancer_embedding = torch.concat((pancancer_embedding, embedding_tensor), dim=0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_samples += cancer_label.size(0)
            all_labels.extend(cancer_label.tolist())
            all_predictions.extend(labels_pred.tolist())
            tepoch.set_postfix(loss=loss.item(), cls_loss=pred_loss.item(), modal_contrast=modal_contrast_loss.item())

        acc = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='macro')
        recall = recall_score(all_labels, all_predictions, average='macro')
        f1 = f1_score(all_labels, all_predictions, average='macro')

        print('fold {} train:, Loss: {:.4f} Acc: {:.4f} Precision: {:.4f} Recall: {:.4f} F1: {:.4f}'
              .format(fold, total_loss / len(dataloader), acc, precision, recall, f1))
        all_labels = torch.Tensor(all_labels)
        torch.save(all_labels, f'train_pancancer_fold{fold}_label.pt')
    torch.save(pancancer_embedding.cpu(), f'train_pancancer_fold{fold}_embedding.pt')

def test_classification(dataloader, model, epoch, cancer, fold, optimizer, omics, criterion):
    total_loss = 0
    model.eval()
    pancancer_embedding = torch.Tensor([]).to(device)
    test_embeddings = []
    test_labels = []
    test_sample_ids = []
    with torch.no_grad():
        with tqdm(dataloader, unit='batch') as tepoch:
            total_samples = 0
            all_labels = []
            all_predictions = []

            for batch, data in enumerate(tepoch):
                tepoch.set_description(f" Epoch {epoch}: ")
                os_event, os_time, omics_data, cancer_label = data
                os_event = os_event.to(device)
                os_time = os_time.to(device)
                for key in omics_data.keys():
                    omics_data[key] = omics_data[key].to(device)
                cancer_label = cancer_label.squeeze().to(device)

                input_x = [omics_data[key] for key in omics_data.keys()]

                raw_expression = omics_data['gex']
                selected_x = [omics_data[key] for key in CLASSIFICATION_KEYS]
                embedding_tensor = model.cross_encoders.get_embedding(
                    selected_x, os_event.size(0), CLASSIFICATION_OMICS,
                    raw_expression=raw_expression)
                pancancer_embedding = torch.concat((pancancer_embedding, embedding_tensor), dim=0)

                classification_pred = model(
                    selected_x, os_event.size(0), CLASSIFICATION_OMICS,
                    raw_expression=raw_expression)
                _, labels_pred = torch.max(classification_pred, 1)

                pred_loss = criterion(classification_pred, cancer_label)
                total_loss += pred_loss.item()

                total_samples += cancer_label.size(0)
                all_labels.extend(cancer_label.tolist())
                all_predictions.extend(labels_pred.tolist())

                tepoch.set_postfix(loss=pred_loss.item())
                test_embeddings.append(embedding_tensor.cpu())
                test_labels.append(cancer_label.cpu())

            acc = accuracy_score(all_labels, all_predictions)
            precision = precision_score(all_labels, all_predictions, average='macro')
            recall = recall_score(all_labels, all_predictions, average='macro')
            f1 = f1_score(all_labels, all_predictions, average='macro')

            print('fold {} test:, Loss: {:.4f} Acc: {:.4f} Precision: {:.4f} Recall: {:.4f} F1: {:.4f}'.
                  format(fold, total_loss / len(dataloader), acc, precision, recall, f1))
            all_labels = torch.Tensor(all_labels)
            all_embeddings = torch.cat(test_embeddings, dim=0)
            torch.save(all_embeddings, f'../result/model/embeddings/test_embeddings_fold{fold}.pt')
            torch.save(torch.cat(test_labels), f'../result/model/embeddings/test_labels_fold{fold}.pt')
            torch.save(all_labels, f'../result/test_pancancer_fold{fold}_label.pt')
            torch.save(pancancer_embedding.cpu(), f'../result/test_pancancer_fold{fold}_embedding.pt')
            return acc, precision, recall, f1

def TCGA_Dataset_classification(fold, epochs, pretrain_model_path, fixed, device_id,use_moe=False, num_experts=3, expert_hidden_dim=128,use_pathway_prior=False, pathway_gene_map=None,contrast_schedule='warmup', contrast_target_weight=0.1, contrast_warmup_epochs=10):
    criterion = torch.nn.CrossEntropyLoss()

    train_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, train_index_path,
                                  fold + 1, )
    test_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, test_index_path,
                                 fold + 1)

    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=64)
    task = {'output_dim': 32}

    model = TransformedDownStreamPredictor(modal_num=4,
        modal_dim=[6016, 6617, 4539, 7460],
        latent_dim=64,
        encoder_hidden_dim=[2048, 512],
        decoder_hidden_dim=[512, 2048],
        pretrain_model_path=pretrain_model_path,
        task=task,
        omics_data_type=omics_data_type,
        fixed=fixed,
        omics=omics,
        kl_loss_weight=0.01,
        use_moe=use_moe,
        num_experts=num_experts,
        expert_hidden_dim=expert_hidden_dim,
        use_pathway_prior=use_pathway_prior,
        pathway_gene_map=pathway_gene_map
                                           )
    model = model.to(device)
    param_groups = [
        {'params': model.cross_encoders.parameters(), 'lr': 0.00001},
        {'params': model.downstream_predictor.parameters(), 'lr': 0.0001},
    ]

    optimizer = torch.optim.Adam(param_groups)
    best_acc = 0
    classification_score = []
    for epoch in range(epochs):
        start_time = time.time()
        contrast_weight = get_contrast_weight(epoch, epochs,
                                              warmup_epochs=contrast_warmup_epochs,
                                              target_weight=contrast_target_weight,
                                              schedule=contrast_schedule)
        train_classification(train_dataloader, model, epoch, 'pancancer', fold, optimizer, omics, criterion,contrast_weight=contrast_weight)

        acc, precision, recall, f1 = test_classification(test_dataloader, model, epoch, 'pancancer', fold, optimizer, omics, criterion)
        if acc > best_acc:
            best_acc = acc
            classification_score = [[fold, acc, precision, recall, f1]]
        classification_score = pd.DataFrame(classification_score, columns=['fold', 'acc', 'precision', 'recall', 'f1'])
        classification_score.to_csv(f'../result/classification_score_fold{fold}.csv')

        print(f'fold {fold} time used: ', time.time() - start_time)

    del model
    del optimizer
    del train_dataloader
    del test_dataloader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def train_dependency(train_loader, model, optimizer, criterion, epoch, device):
    model.train()
    total_loss = 0
    for batch_idx, (omics, labels, gene_idx) in enumerate(train_loader):
        # 将各组学数据移到设备
        input_x = [omics['gex'].to(device), omics['methy'].to(device),
                   omics['mut'].to(device), omics['cna'].to(device)]
        raw_expr = omics['gex'].to(device)
        labels = labels.to(device)
        gene_idx = gene_idx.to(device)

        optimizer.zero_grad()
        pred = model(input_x, input_x[0].size(0), {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3},
                     raw_expression=raw_expr, gene_idx=gene_idx)
        loss = criterion(pred, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

        if batch_idx % 100 == 0:
            print(f'Train Epoch {epoch} [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}')
    avg_loss = total_loss / len(train_loader)
    print(f'====> Epoch {epoch} Average loss: {avg_loss:.4f}')
    return avg_loss

def test_dependency(test_loader, model, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for omics, labels, gene_idx in test_loader:
            input_x = [omics['gex'].to(device), omics['methy'].to(device),
                       omics['mut'].to(device), omics['cna'].to(device)]
            raw_expr = omics['gex'].to(device)
            labels = labels.to(device)
            gene_idx = gene_idx.to(device)
            pred = model(input_x, input_x[0].size(0), {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3},
                     raw_expression=raw_expr, gene_idx=gene_idx)
            loss = criterion(pred, labels)
            total_loss += loss.item()
    avg_loss = total_loss / len(test_loader)
    print(f'Test loss: {avg_loss:.4f}')
    return avg_loss


def _load_gene_fingerprints(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Gene fingerprint file not found: {path}')
    if path.suffix.lower() == '.npy':
        matrix = np.load(path)
    else:
        matrix = pd.read_csv(path, index_col=0).to_numpy()
    if matrix.ndim != 2:
        raise ValueError(f'Fingerprint matrix must be 2D, received {matrix.shape}')
    return torch.tensor(matrix, dtype=torch.float32)


def train_dependency_head(
        fold,
        epochs,
        pretrain_model_path,
        device_id,
        gene_fingerprint_file,
        use_moe=True,
        num_experts=3,
        expert_hidden_dim=128,
        use_pathway_prior=True,
        pathway_gene_map=None,
        batch_size=32,
        lr=1e-3):
    """Train dependency head with real, fixed gene fingerprints.

    Random fingerprints are not permitted because they make the biological comparison
    uninterpretable.
    """
    train_dataset_full = DepMapDataset(
        omics_dir='E:/cancer/TMO-Net-master/dataset/omics/',
        dependency_file='../dataset/dependency.csv'
    )
    train_size = int(0.8 * len(train_dataset_full))
    val_size = len(train_dataset_full) - train_size
    generator = torch.Generator().manual_seed(66)
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset_full, [train_size, val_size], generator=generator
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    pretrained_net = TransformedNet(
        modal_num=4,
        modal_dim=[6016, 6617, 4539, 7460],
        latent_dim=64,
        encoder_hidden_dims=[2048, 512],
        decoder_hidden_dims=[512, 2048],
        omics_data_type=omics_data_type,
        kl_loss_weight=0.01,
        transformer_layers=2,
        transformer_heads=8,
        transformer_dim=512,
        use_moe=use_moe,
        num_experts=num_experts,
        expert_hidden_dim=expert_hidden_dim,
        use_pathway_prior=use_pathway_prior,
        pathway_gene_map=pathway_gene_map,
        pathway_attention_bias=pathway_attention_bias,
        pathway_hierarchy_mask=pathway_hierarchy_mask,
    ).to(device)

    checkpoint = torch.load(pretrain_model_path, map_location=device)
    pretrained_net.load_state_dict(checkpoint, strict=False)

    gene_fingerprints = _load_gene_fingerprints(gene_fingerprint_file)
    expected_genes = len(train_dataset_full.dep_genes)
    if gene_fingerprints.shape[0] != expected_genes:
        raise ValueError(
            f'Fingerprint rows ({gene_fingerprints.shape[0]}) do not match '
            f'DepMap genes ({expected_genes}). Align by gene symbol before training.'
        )

    model = DependencyPredictor(
        pretrained_net=pretrained_net,
        fingerprint_dim=gene_fingerprints.shape[1],
        gene_fingerprint_matrix=gene_fingerprints,
        freeze_feature_extractor=True,
    ).to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    criterion = nn.MSELoss()
    best_val_loss = float('inf')

    for epoch in range(epochs):
        train_loss = train_dependency(train_loader, model, optimizer, criterion, epoch, device)
        val_loss = test_dependency(val_loader, model, criterion, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs('../result', exist_ok=True)
            torch.save(
                {
                    'state_dict': model.state_dict(),
                    'best_val_loss': best_val_loss,
                    'fingerprint_dim': gene_fingerprints.shape[1],
                },
                f'../result/dependency_head_fold{fold}.pt'
            )



def multiprocessing_train_fold(folds, function, func_args_list):
    processes = []
    for i in range(folds):
        p = mp.Process(target=function, args=func_args_list[i])
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

 



#example of TMO-Net pre-training for 5-folds

#device_ids = [0, 1, 2, 3, 4]
# device_ids = [None] * 5
# folds = 5
# pretrain_epochs = 50
# downstream_epochs = 20
#
# #   TMO-Net 5-fold pre-training
# pretrain_func_args = [(i, pretrain_epochs, device_ids[i]) for i in range(folds)]
# multiprocessing_train_fold(folds, TCGA_Dataset_pretrain, pretrain_func_args)
#
# #   Pan-cancer classification
#
# class_func_args = [(i, downstream_epochs, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
#                     False, device_ids[i]) for i in range(folds)]
# multiprocessing_train_fold(folds, TCGA_Dataset_classification, class_func_args)
# """
# #   Pan-cancer survival
# """
# cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
# survival_func_args = [(i, downstream_epochs, cancer_type_list, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
#                        False, device_ids[i]) for i in range(folds)]
# multiprocessing_train_fold(folds, TCGA_Dataset_survival_prediction, survival_func_args)
# train_dependency_head(fold=5, epochs=20,
#                       pretrain_model_path='../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt',
#                       device_id=None,
#                       use_moe=True, num_experts=3)




#TCGA_Dataset_pretrain(0, 200, None, use_moe=True, num_experts=3,
#    use_pathway_prior=True,
#    pathway_gene_map=pathway_gene_map,)
  #example of TMO-Net one fold training


#TCGA_Dataset_classification(0, 200, f'../model/model_dict/TCGA_pancancer_pretrain_model_fold0_dim64.pt', False, 0, use_moe=True, num_experts=3)
if __name__ == '__main__':
    # Choose one experiment explicitly. Importing this module no longer starts training.
    cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
    TCGA_Dataset_survival_prediction(
        0,
        200,
        cancer_type_list,
        '../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_dim64.pt',
        False,
        0,
        use_moe=True,
        num_experts=3,
        use_pathway_prior=True,
        pathway_gene_map=pathway_gene_map,
    )
