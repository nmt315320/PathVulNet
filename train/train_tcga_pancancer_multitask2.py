# -*- coding: utf-8 -*-
import os
import sys
from typing import Any
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from dataset.dataset import CancerDataset
from dataset.depmap_dataset import DepMapDataset
from model.DependencyPredictor import DependencyPredictor
#from util.gene_fingerprint import build_gene_fingerprint
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr
from model.Transformed_model import  TransformedDownStreamPredictor, dfs_freeze, un_dfs_freeze, TransformedNet
from model.TMO_Net_model import TMO_Net, DownStream_predictor, dfs_freeze, un_dfs_freeze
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

from model.pathway_utils import load_pathway_gene_map, get_pathway_attention_bias
logme = LogME(regression=False)

with open('../TCGA_PanCancer_Dataset/gene_names.csv', 'r') as f:
    gene_names = [line.strip() for line in f]


pathway_gmt = '../TCGA_PanCancer_Dataset/Reactome_2024.gmt'   # 请替换为实际路径
pathway_gene_map = load_pathway_gene_map(pathway_gmt, gene_names)

pathway_relation_file = '../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt'  # 请替换为实际路径
pathway_ids = list(pathway_gene_map.keys())
pathway_attention_bias = get_pathway_attention_bias(pathway_relation_file, pathway_ids, species_prefix='R-HSA', temperature=1e-3)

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
    """
    动态计算模态对比损失权重
    schedule: 'warmup', 'cosine', 'constant'
    """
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
    #torch.cuda.manual_seed(seed)
    #torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device('cpu')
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

# omics_data_type = ['gaussian', 'gaussian']
omics_data_type = ['gaussian', 'gaussian', 'gaussian', 'gaussian']

# omics_data_type = ['bernoulli', 'bernoulli', 'bernoulli', 'bernoulli']

omics = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
incomplete_omics = {'gex': 0, 'methy': 1}

def compute_ig_for_samples(model, dataloader, device, num_samples=10):
    ig = IntegratedGradients(model)
    attributions = []
    sample_ids = []
    for i, data in enumerate(dataloader):
        if i >= num_samples:
            break
        os_event, os_time, omics_data, cancer_label = data
        input_x = [omics_data[key] for key in ['gex', 'methy', 'cna']]  # 根据模型输入调整
        input_tensor = torch.cat(input_x, dim=1)  # 需要与模型输入匹配
        input_tensor.requires_grad = True
        # 获取预测类别
        output = model(input_x, os_event.size(0), {'gex':0, 'methy':1, 'cna':3})
        pred_class = output.argmax(dim=1)
        # 计算归因
        attr = ig.attribute(input_tensor, target=pred_class, n_steps=50)
        attributions.append(attr.cpu())
        sample_ids.append(omics_data.get('sample_id', i))
    torch.save(attributions, '../result/model/attributions/test_ig_attributions.pt')


def train_pretrain(train_dataloader, model, epoch, cancer, optimizer, dsc_optimizer, fold, pretrain_omics, contrast_weight=0.1):
    model.train()
    # model = model.state_dict()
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
    pancancer_embedding = torch.Tensor([])
    all_label = torch.Tensor([])
    all_modal_embeddings = []
    with tqdm(train_dataloader, unit='batch') as tepoch:
        print(tepoch)
        for batch, data in enumerate(tepoch):
            tepoch.set_description(f" Epoch {epoch}: ")
            os_event, os_time,  omics_data, cancer_label = data
            #cancer_label = cancer_label.cuda()
            cancer_label = cancer_label.squeeze()
            all_label = torch.concat((all_label, cancer_label), dim=0)

            input_x = []
            for key in omics_data.keys():
                omic = omics_data[key]
                #omic = omic.cuda()
                # print(omic)
                input_x.append(omic)
            un_dfs_freeze(model.discriminator)
            un_dfs_freeze(model.infer_discriminator)
            cross_infer_dsc_loss, dsc_loss = model.compute_dsc_loss(input_x, os_event.size(0), pretrain_omics)
            # recon_omics = model.cross_modal_generation(input_x[:2], incomplete_omics)
            ad_loss = cross_infer_dsc_loss + dsc_loss
            total_ad_loss += dsc_loss.item()

            dsc_optimizer.zero_grad()
            #ad_loss.backward(retain_graph=True)
            ad_loss.backward()
            dsc_optimizer.step()

            dfs_freeze(model.discriminator)
            dfs_freeze(model.infer_discriminator)
            raw_expression = omics_data['gex']  # 提取原始表达数据，形状 [batch, n_genes]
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
            # loss = ce_loss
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
        torch.save(pancancer_embedding,
                   f'../result/model/embeddings/train_pancancer_embedding_fold{fold}_epoch{epoch}.pt')
        torch.save(all_label, f'../result/model/embeddings/train_labels_fold{fold}_epoch{epoch}.pt')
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
    total_modal_contrast_loss = 0  # 新增
    Loss = []
    pancancer_embedding = torch.Tensor([])
    all_label = torch.Tensor([])
    with torch.no_grad():
        with tqdm(test_dataloader, unit='batch') as tepoch:
            for batch, data in enumerate(tepoch):
                tepoch.set_description(f" Epoch {epoch}: ")
                os_event, os_time, omics_data, cancer_label = data
                cancer_label = cancer_label.squeeze()
                all_label = torch.concat((all_label, cancer_label), dim=0)
                input_x = []
                for key in omics_data.keys():
                    omic = omics_data[key]
                    input_x.append(omic)

                cross_infer_dsc_loss, dsc_loss = model.compute_dsc_loss(input_x, os_event.size(0), pretrain_omics)
                total_cross_infer_dsc_loss += cross_infer_dsc_loss.item()

                raw_expression = omics_data['gex']
                loss, self_elbo, cross_elbo, cross_infer_loss, dsc_loss = model.compute_generate_loss(
                    input_x, os_event.size(0), pretrain_omics
                )
                # 获取嵌入和模态列表
                multi_embedding, modal_embeddings = model.get_embedding(
                    input_x, os_event.size(0), pretrain_omics,
                    raw_expression=raw_expression, return_modalities=True
                )
                # 计算模态对比损失（仅监控）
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
                                   modal_contrast=modal_contrast_loss.item())  # 可选

            # 打印平均值
            print('test total loss: ', total_loss / len(test_dataloader))
            print('test self elbo loss: ', total_self_elbo / len(test_dataloader))
            print('test cross elbo loss: ', total_cross_elbo / len(test_dataloader))
            print('test cross infer loss: ', total_cross_infer_loss / len(test_dataloader))
            print('test ad loss', total_cross_infer_dsc_loss / len(test_dataloader))
            print('test dsc loss', total_dsc_loss / len(test_dataloader))
            print('test modal contrast loss: ', total_modal_contrast_loss / len(test_dataloader))
            Loss.append(total_dsc_loss / len(test_dataloader))
            torch.save(pancancer_embedding,
                       f'../result/model/model_dict/TCGA_pancancer_multi_test_embedding_fold{fold}_epoch{epoch}.pt')
            torch.save(all_label, f'../result/model/model_dict/TCGA_pancancer_test_fold{fold}_epoch{epoch}_all_label.pt')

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

    train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True)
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
                           loss_weight_self=1.0,
                           loss_weight_cross=0.1,
                           loss_weight_infer=0.1,
                           loss_weight_adv=0.01)
    print(len(train_dataset))

    # 优化器：生成器和判别器使用相同学习率
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    dsc_parameters = list(model.discriminator.parameters()) + list(model.infer_discriminator.parameters())
    dsc_optimizer = torch.optim.Adam(dsc_parameters, lr=lr, weight_decay=weight_decay)

    # 学习率调度器（ReduceLROnPlateau）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # 早停
    early_stopping = EarlyStopping(patience=patience, min_delta=0.001)

    Loss_list = []
    test_Loss_list = []
    pretrain_score_list = []
    best_val_loss = float('inf')
    final_epoch = -1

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

        # 验证损失（取平均）
        val_loss_list = val_pretrain(test_dataloader, model, epoch, 'PanCancer', fold, omics)
        val_loss = val_loss_list[-1] if isinstance(val_loss_list, list) else val_loss_list
        test_Loss_list.append(val_loss_list)

        # 学习率调度（基于验证损失）
        scheduler.step(val_loss)

        # 早停判断
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"Early stopping at epoch {epoch}")
            final_epoch = epoch
            break

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{fold}_best.pt')

        print(f'fold{fold} time used: ', time.time() - start_time)
    # import shutil
    # chosen_epoch = best_epoch if best_epoch != -1 else final_epoch
    # src_embed = f'../result/model/embeddings/train_pancancer_embedding_fold{fold}_epoch{chosen_epoch}.pt'
    # dst_embed = f'../result/model/embeddings/final_embedding_fold{fold}.pt'
    # shutil.copy(src_embed, dst_embed)
    # print(f"Final embedding saved from epoch {chosen_epoch}")
    # 保存最终模型和训练记录
    model_dict = model.state_dict()
    Loss_list = torch.Tensor(Loss_list)
    test_Loss_list = torch.Tensor(test_Loss_list)
    pretrain_score_list = pd.DataFrame(pretrain_score_list, columns=['pretrain_score'])
    pretrain_score_list.to_csv(f'../result/pretrain_score_list_fold{fold}.csv')
    torch.save(test_Loss_list, f'../result/model/model_dict/TCGA_pancancer_pretrain_test_loss_fold{fold}.pt')
    torch.save(Loss_list, f'../result/model/model_dict/TCGA_pancancer_pretrain_train_loss_fold{fold}.pt')
    torch.save(model_dict, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{fold}_dim64.pt')

#   survival prediction
def train_survival(train_dataloader, model, epoch, cancer, fold, optimizer, omics, contrast_weight=0.1):
    model.train()
    print(f'-----start {cancer} epoch {epoch} training-----')
    total_loss = 0
    train_risk_score = torch.Tensor([])
    train_censors = torch.Tensor([])
    train_event_times = torch.Tensor([])
    with tqdm(train_dataloader, unit='batch') as tepoch:
        for batch, data in enumerate(tepoch):
            tepoch.set_description(f" Epoch {epoch}: ")
            os_event, os_time, omics_data, _ = data
            #os_event = os_event.cuda()
            #os_time = os_time.cuda()
            train_censors = torch.concat((train_censors, os_event))
            train_event_times = torch.concat((train_event_times, os_time))

            input_x = [omics_data[key] for key in omics_data.keys()]
            raw_expression = omics_data['gex']


            risk_score = model(input_x, os_event.size(0), omics)
            #pretrain_loss, _, _, _, _ = model.cross_encoders.compute_generate_loss(input_x, os_event.size(0), omics)
            #train_risk_score = torch.concat((train_risk_score, risk_score))
            CoxLoss = cox_loss(os_time, os_event, risk_score)
            _, modal_embeddings = model.cross_encoders.get_embedding(
                input_x, os_event.size(0), omics,
                raw_expression=raw_expression, return_modalities=True)
            modal_contrast_loss = model.cross_encoders.modal_contrastive_loss(modal_embeddings, temperature=0.1)
            loss = CoxLoss + contrast_weight * modal_contrast_loss
            total_loss += CoxLoss.item()
            train_risk_score = torch.concat((train_risk_score, risk_score))
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tepoch.set_postfix(loss=CoxLoss.item(), modal_contrast=modal_contrast_loss.item())


        print('cox loss: ', total_loss / len(train_dataloader))
        train_c_index = concordance_index(train_event_times.detach().cpu().numpy(),
                                          -train_risk_score.detach().cpu().numpy(),
                                          train_censors.detach().cpu().numpy())

        print(f'{cancer} train survival c-index: ', train_c_index)
        c_index = pd.DataFrame(train_c_index, columns=['fold', 'acc', 'precision', 'recall', 'f1'])
        c_index .to_csv(f'../result/train_c_index_fold{fold}.csv')

def cal_c_index(dataloader, model, best_c_index, best_c_indices, omics):
    model.eval()
    best_c_index_list = best_c_indices
    device = next(model.parameters()).device

    with torch.no_grad():
        risk_scores = {
            'all': torch.zeros((len(dataloader)), device=device),
            # 'gex': torch.zeros((len(dataloader)), device=device),
            # 'mut': torch.zeros((len(dataloader)), device=device),
            # 'cnv': torch.zeros((len(dataloader)), device=device),
            # 'gex_cnv': torch.zeros((len(dataloader)), device=device),
            # 'gex_mut': torch.zeros((len(dataloader)), device=device),
            # 'cnv_mut': torch.zeros((len(dataloader)), device=device),
        }

        censors = torch.zeros((len(dataloader)))
        event_times = torch.zeros((len(dataloader)))

        for i, data in enumerate(dataloader):
            os_event, os_time, omics_data, cancer_label = data
            input_x = [omics_data[key] for key in omics_data.keys()]
            os_event = os_event
            os_time = os_time

            survival_risk = model(input_x, os_event.size(0), omics)

            # gex_survival_risk = model(input_x, os_event.size(0), {'gex': 0})
            # mut_survival_risk = model([input_x[2]], os_event.size(0), {'mut': 2})
            # cnv_survival_risk = model([input_x[3]], os_event.size(0), {'cnv': 3})
            #
            # gex_cnv_survival_risk = model([input_x[0], input_x[3]], os_event.size(0), {'gex': 0, 'cnv': 3})
            # gex_mut_survival_risk = model([input_x[0], input_x[2]], os_event.size(0), {'gex': 0, 'mut': 2})
            # cnv_mut_survival_risk = model([input_x[2], input_x[3]], os_event.size(0), {'mut': 2, 'cnv': 3})
            #
            # risk_scores['gex'][i] = gex_survival_risk
            # risk_scores['mut'][i] = mut_survival_risk
            # risk_scores['cnv'][i] = cnv_survival_risk
            # risk_scores['gex_mut'][i] = gex_mut_survival_risk
            # risk_scores['gex_cnv'][i] = gex_cnv_survival_risk
            # risk_scores['cnv_mut'][i] = cnv_mut_survival_risk
            risk_scores['all'][i] = survival_risk
            censors[i] = os_event
            event_times[i] = os_time

        c_indices = {}
        for key in risk_scores.keys():
            c_indices[key] = concordance_index(event_times.cpu().numpy(), -risk_scores[key].cpu().numpy(),
                                               censors.cpu().numpy())

        if c_indices['all'] > best_c_index:
            best_c_index = c_indices['all']
            best_c_index_list = [c_indices[key] for key in c_indices.keys()]

        print(f'test survival c-index: ', c_indices)

    return best_c_index_list, best_c_index


def TCGA_Dataset_survival_prediction(fold, epochs, cancer_types, pretrain_model_path, fixed, device_id,use_moe=False, num_experts=3, expert_hidden_dim=128,use_pathway_prior=False, pathway_gene_map=None,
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
        #torch.cuda.set_device(device_id)
        #model.cuda()
        param_groups = [
            {'params': model.cross_encoders.parameters(), 'lr': 0.00001},
            {'params': model.downstream_predictor.parameters(), 'lr': 0.00001},

        ]
        optimizer = torch.optim.Adam(param_groups)
        best_c_index = 0
        best_c_indices = []
        for epoch in range(epochs):
            # adjust_learning_rate(optimizer, epoch, 0.0001)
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

        #   clean memory of gpu cuda
        del model
        del optimizer
        del train_dataloader
        del test_dataloader
        torch.cuda.empty_cache()

    pancancer_c_index = pd.DataFrame(pancancer_c_index,
                                     columns=['cancer', 'multiomics'])

    pancancer_c_index.to_csv(f'../result/all_pancancer_pretrain_cross_encoders_c_index_fold{fold}_all_omics.csv',
                             encoding='utf-8')


#   cancer classification
def train_classification(dataloader, model, epoch, cancer, fold, optimizer, omics, criterion, contrast_weight=0.1):
    total_loss = 0
    model.train()
    pancancer_embedding = torch.Tensor([])
    with tqdm(dataloader, unit='batch') as tepoch:
        total_samples = 0
        all_labels = []
        all_predictions = []

        for batch, data in enumerate(tepoch):
            tepoch.set_description(f" Epoch {epoch}: ")
            os_event, os_time, omics_data, cancer_label = data
            #cancer_label = cancer_label.cuda()
            cancer_label = cancer_label.squeeze()

            input_x = [omics_data[key] for key in omics_data.keys()]
            raw_expression = omics_data['gex']
            classification_pred = model([input_x[0], input_x[1], input_x[3]], os_event.size(0), {'gex': 0, 'methy': 1, 'cna': 3})
            _, labels_pred = torch.max(classification_pred, 1)
            pred_loss = criterion(classification_pred, cancer_label)
            # 获取模态嵌入并计算对比损失
            _, modal_embeddings = model.cross_encoders.get_embedding(
                input_x, os_event.size(0), omics,
                raw_expression=raw_expression, return_modalities=True)
            modal_contrast_loss = model.cross_encoders.modal_contrastive_loss(modal_embeddings, temperature=0.1)
            #pretrain_loss, _, _, _, _ = model.cross_encoders.compute_generate_loss([input_x[0], input_x[1], input_x[3]], os_event.size(0), {'gex': 0, 'methy': 1, 'cna': 3})
            loss = pred_loss + contrast_weight * modal_contrast_loss
            total_loss += pred_loss.item()
            #pred_loss = criterion(classification_pred, cancer_label)
            #total_loss += pred_loss.item()
            #loss = pred_loss

            embedding_tensor = model.cross_encoders.get_embedding(input_x, os_event.size(0), omics,
                                                                  raw_expression=raw_expression)
            pancancer_embedding = torch.concat((pancancer_embedding, embedding_tensor), dim=0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_samples += cancer_label.size(0)
            all_labels.extend(cancer_label.tolist())
            all_predictions.extend(labels_pred.tolist())
            tepoch.set_postfix(loss=loss.item(), cls_loss=pred_loss.item(), modal_contrast=modal_contrast_loss.item())
            #tepoch.set_postfix(loss=pred_loss.item())

        # Calculate accuracy, precision, recall and F1 score
        acc = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='macro')
        recall = recall_score(all_labels, all_predictions, average='macro')
        f1 = f1_score(all_labels, all_predictions, average='macro')

        print('fold {} train:, Loss: {:.4f} Acc: {:.4f} Precision: {:.4f} Recall: {:.4f} F1: {:.4f}'
              .format(fold, total_loss / len(dataloader), acc, precision, recall, f1))
        all_labels = torch.Tensor(all_labels)
        torch.save(all_labels, f'train_pancancer_fold{fold}_label.pt')
    torch.save(pancancer_embedding, f'train_pancancer_fold{fold}_embedding.pt')


def test_classification(dataloader, model, epoch, cancer, fold, optimizer, omics, criterion):
    total_loss = 0
    model.eval()
    pancancer_embedding = torch.Tensor([])
    test_embeddings = []
    test_labels = []
    test_sample_ids = []  # 需要从 dataset 获取 sample_id
    with torch.no_grad():
        with tqdm(dataloader, unit='batch') as tepoch:
            total_samples = 0
            all_labels = []
            all_predictions = []

            for batch, data in enumerate(tepoch):
                tepoch.set_description(f" Epoch {epoch}: ")
                os_event, os_time, omics_data, cancer_label = data
                #cancer_label = cancer_label.cuda()
                cancer_label = cancer_label.squeeze()

                input_x = [omics_data[key] for key in omics_data.keys()]

                embedding_tensor = model.cross_encoders.get_embedding(input_x[:2], os_event.size(0), {'gex': 0, 'methy': 1})
                pancancer_embedding = torch.concat((pancancer_embedding, embedding_tensor), dim=0)

                classification_pred = model([input_x[0], input_x[1], input_x[3]], os_event.size(0), {'gex': 0, 'methy': 1, 'cna': 3})
                _, labels_pred = torch.max(classification_pred, 1)

                pred_loss = criterion(classification_pred, cancer_label)
                total_loss += pred_loss.item()

                total_samples += cancer_label.size(0)
                all_labels.extend(cancer_label.tolist())
                # print('test pred label', labels_pred)
                all_predictions.extend(labels_pred.tolist())

                tepoch.set_postfix(loss=pred_loss.item())
                test_embeddings.append(embedding_tensor.cpu())
                test_labels.append(cancer_label.cpu())
            # 如果 dataset 支持，获取 sample_id
            # test_sample_ids.append(sample_id)
            # Calculate accuracy, precision, recall and F1 score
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
            torch.save(pancancer_embedding, f'../result/test_pancancer_fold{fold}_embedding.pt')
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
        use_pathway_prior=use_pathway_prior,  # 新增
        pathway_gene_map=pathway_gene_map
                                           )

    #torch.cuda.set_device(device_id)
    #model.cuda()
    param_groups = [
        {'params': model.cross_encoders.parameters(), 'lr': 0.00001},
        {'params': model.downstream_predictor.parameters(), 'lr': 0.0001},
    ]

    optimizer = torch.optim.Adam(param_groups)
    best_acc = 0
    classification_score = []
    for epoch in range(epochs):
        # adjust_learning_rate(optimizer, epoch, 0.0001)

        start_time = time.time()
        contrast_weight = get_contrast_weight(epoch, epochs,
                                              warmup_epochs=contrast_warmup_epochs,
                                              target_weight=contrast_target_weight,
                                              schedule=contrast_schedule)
        train_classification(train_dataloader, model, epoch, 'pancancer', fold, optimizer, omics, criterion,contrast_weight=contrast_weight)

        acc, precision, recall, f1 = test_classification(test_dataloader, model, epoch, 'pancancer', fold, optimizer, omics, criterion)
        if acc > best_acc:
            classification_score = [[fold, acc, precision, recall, f1]]
        classification_score = pd.DataFrame(classification_score, columns=['fold', 'acc', 'precision', 'recall', 'f1'])
        classification_score.to_csv(f'../result/classification_score_fold{fold}.csv')

        print(f'fold {fold} time used: ', time.time() - start_time)

    #   clean memory of gpu cuda
    del model
    del optimizer
    del train_dataloader
    del test_dataloader
    #torch.cuda.empty_cache()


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
        pred = model(input_x, input_x[0].size(0), omics, raw_expression=raw_expr, gene_idx=gene_idx)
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
            pred = model(input_x, input_x[0].size(0), omics, raw_expression=raw_expr, gene_idx=gene_idx)
            loss = criterion(pred, labels)
            total_loss += loss.item()
    avg_loss = total_loss / len(test_loader)
    print(f'Test loss: {avg_loss:.4f}')
    return avg_loss


def train_dependency_head(fold, epochs, pretrain_model_path, device_id,
                          use_moe=True, num_experts=3, expert_hidden_dim=128,
                          use_pathway_prior=True, pathway_gene_map=None,
                          batch_size=32, lr=1e-3):
    # 加载 DepMap 数据集
    train_dataset = DepMapDataset(
        omics_dir='E:/cancer/TMO-Net-master/dataset/omics/',
        dependency_file='../dataset/dependency.csv'
        #gene_effect_file='../TCGA_PanCancer_Dataset/CRISPRGeneEffect.csv'
        #sample_list=None,  # 可指定细胞系列表
        #gene_list=None  # 可指定基因列表
    )
    # 划分训练/验证集
    from sklearn.model_selection import train_test_split
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    train_loader: DataLoader[Any] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 加载预训练的特征提取器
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
        pathway_attention_bias=pathway_attention_bias
    )
    pretrained_net.load_state_dict(torch.load(pretrain_model_path, map_location='cpu'))
    # 冻结特征提取器
    for param in pretrained_net.parameters():
        param.requires_grad = False

    # 构建基因指纹矩阵（需要预先导入指纹数据，假设为 fingerprint_tensor）
    # 这里简单起见，用随机指纹演示（实际应使用 MSigDB 构建）
    num_genes = len(train_dataset.dataset.dep_genes)
    fingerprint_dim = 3115
    gene_fingerprints = torch.randn(num_genes, fingerprint_dim)  # 替换为真实指纹
    model = DependencyPredictor(pretrained_net, gene_fingerprints)
    model = model.to(device)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )
    #optimizer = torch.optim.Adam(model.regressor.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        train_loss = train_dependency(train_loader, model, optimizer, criterion, epoch, device)
        val_loss = test_dependency(val_loader, model, criterion, device)
        # 保存最佳模型
        if epoch == 0 or val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'../result/dependency_head_fold{fold}.pt')


#   multiprocessing pretrain_fold
def multiprocessing_train_fold(folds, function, func_args_list):
    processes = []
    for i in range(folds):
        p = mp.Process(target=function, args=func_args_list[i])
        p.start()
        processes.append(p)

    for p in processes:
        p.join()


"""
#example of TMO-Net pre-training for 5-folds

device_ids = [0, 1, 2, 3, 4]
folds = 5
pretrain_epochs = 50
downstream_epochs = 20

#   TMO-Net 5-fold pre-training
pretrain_func_args = [(i, pretrain_epochs, device_ids[i]) for i in range(folds)]
multiprocessing_train_fold(folds, TCGA_Dataset_pretrain, pretrain_func_args)

#   Pan-cancer classification

class_func_args = [(i, downstream_epochs, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
                    False, device_ids[i]) for i in range(folds)]
multiprocessing_train_fold(folds, TCGA_Dataset_classification, class_func_args)
"""
#   Pan-cancer survival
"""
cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
survival_func_args = [(i, downstream_epochs, cancer_type_list, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
                       False, device_ids[i]) for i in range(folds)]
multiprocessing_train_fold(folds, TCGA_Dataset_survival_prediction, survival_func_args)




"""
  #example of TMO-Net one fold training


# TCGA_Dataset_classification(0, 20, f'../model/model_dict/TCGA_pancancer_pretrain_model_fold0_dim64.pt',
#                              False, 0)
# cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
# TCGA_Dataset_survival_prediction(0, 2, cancer_type_list, f'../model/model_dict/TCGA_pancancer_pretrain_model_fold0_dim64.pt',
#                                  False, 0)

# train_dependency_head(fold=0, epochs=20,
#                       pretrain_model_path='../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt',
#                       device_id=None,
#                       use_moe=True, num_experts=3)
"""
TCGA_Dataset_pretrain(0, 100, None, use_moe=True, num_experts=3)


  #example of TMO-Net one fold training


TCGA_Dataset_classification(0, 200, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt',
                             False, 0)
cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
TCGA_Dataset_survival_prediction(0, 200, cancer_type_list, f'../model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt',
                                 False, 0)

#train_dependency_head(fold=0, epochs=200,
#                      pretrain_model_path='../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt',
#                      device_id=None,
#                      use_moe=True, num_experts=3)
#

device_ids = [None] * 5
folds = 5
pretrain_epochs = 50
downstream_epochs = 20

#   TMO-Net 5-fold pre-training
pretrain_func_args = [(i, pretrain_epochs, device_ids[i]) for i in range(folds)]
multiprocessing_train_fold(folds, TCGA_Dataset_pretrain, pretrain_func_args)

#   Pan-cancer classification

class_func_args = [(i, downstream_epochs, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
                    False, device_ids[i]) for i in range(folds)]
multiprocessing_train_fold(folds, TCGA_Dataset_classification, class_func_args)
"""
#   Pan-cancer survival
"""
cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
survival_func_args = [(i, downstream_epochs, cancer_type_list, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
                       False, device_ids[i]) for i in range(folds)]
multiprocessing_train_fold(folds, TCGA_Dataset_survival_prediction, survival_func_args)
"""
train_dependency_head(fold=5, epochs=200,
                      pretrain_model_path='../result/model/model_dict/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
                      device_id=None,
                      use_moe=True, num_experts=3)
