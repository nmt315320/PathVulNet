import os
import sys
from typing import Any
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dataset.dataset import CancerDataset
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

logme = LogME(regression=False)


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

omics_data_type = ['gaussian', 'gaussian', 'gaussian', 'gaussian']
omics = {'gex': 0, 'methy': 1, 'mut': 2, 'cna': 3}
incomplete_omics = {'gex': 0, 'methy': 1}

# 确保结果目录存在
os.makedirs('../result/model/embeddings', exist_ok=True)
os.makedirs('../result/model/model_dict', exist_ok=True)
os.makedirs('../result/predictions', exist_ok=True)


def train_pretrain(train_dataloader, model, epoch, cancer, optimizer, dsc_optimizer, fold, pretrain_omics):
    model.train()
    print(f'-----start epoch {epoch} training-----')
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

    with tqdm(train_dataloader, unit='batch') as tepoch:
        for batch, data in enumerate(tepoch):
            tepoch.set_description(f" Epoch {epoch}: ")
            os_event, os_time,  omics_data, cancer_label = data
            cancer_label = cancer_label.squeeze()
            all_label = torch.concat((all_label, cancer_label), dim=0)

            input_x = [omics_data[key] for key in omics_data.keys()]
            un_dfs_freeze(model.discriminator)
            un_dfs_freeze(model.infer_discriminator)
            cross_infer_dsc_loss, dsc_loss = model.compute_dsc_loss(input_x, os_event.size(0), pretrain_omics)
            ad_loss = cross_infer_dsc_loss + dsc_loss
            total_ad_loss += dsc_loss.item()

            dsc_optimizer.zero_grad()
            ad_loss.backward(retain_graph=True)
            dsc_optimizer.step()

            dfs_freeze(model.discriminator)
            dfs_freeze(model.infer_discriminator)
            loss, self_elbo, cross_elbo, cross_infer_loss, dsc_loss = model.compute_generate_loss(input_x, os_event.size(0), pretrain_omics)

            total_self_elbo += self_elbo.item()
            total_cross_elbo += cross_elbo.item()
            total_cross_infer_loss += cross_infer_loss.item()
            multi_embedding = model.get_embedding(input_x, os_event.size(0), pretrain_omics)

            pancancer_embedding = torch.concat((pancancer_embedding, multi_embedding), dim=0)
            contrastive_loss = model.contrastive_loss(multi_embedding, cancer_label)
            loss += contrastive_loss
            total_dsc_loss += dsc_loss.item()
            total_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tepoch.set_postfix(loss=loss.item(), self_elbo_loss=self_elbo.item(), cross_elbo_loss=cross_elbo.item(),
                               cross_infer_loss=cross_infer_loss.item(), dsc_loss=dsc_loss.item())

        print('total loss: ', total_loss / len(train_dataloader))
        Loss.append(total_loss / len(train_dataloader))
        print('self elbo loss: ', total_self_elbo / len(train_dataloader))
        print('cross elbo loss: ', total_cross_elbo / len(train_dataloader))
        print('cross infer loss: ', total_cross_infer_loss / len(train_dataloader))
        print('ad loss', total_ad_loss / len(train_dataloader))
        print('dsc loss', total_dsc_loss / len(train_dataloader))

        pretrain_score = logme.fit(pancancer_embedding.detach().cpu().numpy(), all_label.cpu().numpy())
        print('pretrain score:', pretrain_score)

        # 保存当前 epoch 的训练集 embedding 和 labels
        torch.save(pancancer_embedding,
                   f'../result/model/embeddings/train_pancancer_embedding_fold{fold}_epoch{epoch}.pt')
        torch.save(all_label,
                   f'../result/model/embeddings/train_labels_fold{fold}_epoch{epoch}.pt')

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
                input_x = [omics_data[key] for key in omics_data.keys()]

                cross_infer_dsc_loss, dsc_loss = model.compute_dsc_loss(input_x, os_event.size(0), pretrain_omics)
                total_cross_infer_dsc_loss += cross_infer_dsc_loss.item()

                loss, self_elbo, cross_elbo, cross_infer_loss, dsc_loss = model.compute_generate_loss(input_x, os_event.size(0), pretrain_omics)
                multi_embedding = model.get_embedding(input_x, os_event.size(0), pretrain_omics)

                pancancer_embedding = torch.concat((pancancer_embedding, multi_embedding), dim=0)
                total_self_elbo += self_elbo.item()
                total_cross_elbo += cross_elbo.item()
                total_cross_infer_loss += cross_infer_loss.item()
                total_dsc_loss += dsc_loss.item()
                total_loss += loss.item()
                tepoch.set_postfix(loss=loss.item(), self_elbo_loss=self_elbo.item(), cross_elbo_loss=cross_elbo.item(),
                                   cross_infer_loss=cross_infer_loss.item(), dsc_loss=dsc_loss.item())

            print('test total loss: ', total_loss / len(test_dataloader))
            print('test self elbo loss: ', total_self_elbo / len(test_dataloader))
            print('test cross elbo loss: ', total_cross_elbo / len(test_dataloader))
            print('test cross infer loss: ', total_cross_infer_loss / len(test_dataloader))
            print('test ad loss', total_cross_infer_dsc_loss / len(test_dataloader))
            print('test dsc loss', total_dsc_loss / len(test_dataloader))
            Loss.append(total_dsc_loss / len(test_dataloader))

            # 保存验证集 embedding 和 labels
            torch.save(pancancer_embedding,
                       f'../result/model/embeddings/val_pancancer_embedding_fold{fold}_epoch{epoch}.pt')
            torch.save(all_label,
                       f'../result/model/embeddings/val_labels_fold{fold}_epoch{epoch}.pt')

            pretrain_score = logme.fit(pancancer_embedding.detach().cpu().numpy(), all_label.cpu().numpy())
            print('pretrain score:', pretrain_score)
    return Loss


def TCGA_Dataset_pretrain(fold, epochs, device_id, cancer_types=None):
    train_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, train_index_path,
                                  fold + 1)
    test_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, test_index_path, fold + 1)

    train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=64)

    model = TMO_Net(4, [6016, 6617, 4539, 7460], 64,
                    [2048, 512], [512, 2048], omics_data_type, 0.01)
    print(len(train_dataset))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)

    dsc_parameters = list(model.discriminator.parameters()) + list(model.infer_discriminator.parameters())
    dsc_optimizer = torch.optim.Adam(dsc_parameters, lr=0.0001)

    Loss_list = []
    test_Loss_list = []
    pretrain_score_list = []
    for epoch in range(epochs):
        start_time = time.time()
        loss, pretrain_score = train_pretrain(train_dataloader, model, epoch, 'PanCancer', optimizer, dsc_optimizer, fold, omics)
        Loss_list.append(loss)
        pretrain_score_list.append(pretrain_score)

        val_loss_list = val_pretrain(test_dataloader, model, epoch, 'PanCancer', fold, omics)
        test_Loss_list.append(val_loss_list)
        print(f'fold{fold} time used: ', time.time() - start_time)

    # 保存训练历史
    history_df = pd.DataFrame({
        'epoch': range(epochs),
        'train_loss': [l[0] for l in Loss_list] if Loss_list and isinstance(Loss_list[0], list) else Loss_list,
        'val_loss': [l[0] for l in test_Loss_list] if test_Loss_list and isinstance(test_Loss_list[0], list) else test_Loss_list,
        'pretrain_score': pretrain_score_list
    })
    history_df.to_csv(f'../result/training_history_fold{fold}.csv', index=False)

    # 保存模型
    torch.save(model.state_dict(), f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{fold}_dim64.pt')


#   survival prediction
def train_survival(train_dataloader, model, epoch, cancer, fold, optimizer, omics):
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
            train_censors = torch.concat((train_censors, os_event))
            train_event_times = torch.concat((train_event_times, os_time))

            input_x = [omics_data[key] for key in omics_data.keys()]
            risk_score = model(input_x, os_event.size(0), omics)
            train_risk_score = torch.concat((train_risk_score, risk_score))
            CoxLoss = cox_loss(os_time, os_event, risk_score)
            loss = CoxLoss
            total_loss += CoxLoss.item()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tepoch.set_postfix(loss=CoxLoss.item())

        print('cox loss: ', total_loss / len(train_dataloader))
        train_c_index = concordance_index(train_event_times.detach().cpu().numpy(),
                                          -train_risk_score.detach().cpu().numpy(),
                                          train_censors.detach().cpu().numpy())
        print(f'{cancer} train survival c-index: ', train_c_index)


def cal_c_index(dataloader, model, best_c_index, best_c_indices, omics):
    model.eval()
    best_c_index_list = best_c_indices
    device = next(model.parameters()).device

    with torch.no_grad():
        risk_scores = {'all': torch.zeros((len(dataloader)), device=device)}
        censors = torch.zeros((len(dataloader)))
        event_times = torch.zeros((len(dataloader)))

        for i, data in enumerate(dataloader):
            os_event, os_time, omics_data, cancer_label = data
            input_x = [omics_data[key] for key in omics_data.keys()]
            survival_risk = model(input_x, os_event.size(0), omics)
            risk_scores['all'][i] = survival_risk
            censors[i] = os_event
            event_times[i] = os_time

        c_indices = {}
        for key in risk_scores.keys():
            c_indices[key] = concordance_index(event_times.cpu().numpy(),
                                               -risk_scores[key].cpu().numpy(),
                                               censors.cpu().numpy())

        if c_indices['all'] > best_c_index:
            best_c_index = c_indices['all']
            best_c_index_list = [c_indices[key] for key in c_indices.keys()]

        print(f'test survival c-index: ', c_indices)
        return best_c_index_list, best_c_index, c_indices


def TCGA_Dataset_survival_prediction(fold, epochs, cancer_types, pretrain_model_path, fixed, device_id):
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
        model = DownStream_predictor(4, [6016, 6617, 4539, 7460], 64, [2048, 512],
                                     [512, 2048], pretrain_model_path, task, omics_data_type, fixed, omics, 0.01)
        param_groups = [
            {'params': model.cross_encoders.parameters(), 'lr': 0.00001},
            {'params': model.downstream_predictor.parameters(), 'lr': 0.00001},
        ]
        optimizer = torch.optim.Adam(param_groups)
        best_c_index = 0
        best_c_indices = []
        epoch_cindex_records = []

        for epoch in range(epochs):
            start_time = time.time()
            train_survival(train_dataloader, model, epoch, cancer, fold, optimizer, omics)
            best_c_indices, best_c_index, c_indices = cal_c_index(test_dataloader, model, best_c_index, best_c_indices, omics)
            # 记录当前 epoch 的 C-index
            epoch_cindex_records.append({'epoch': epoch, **c_indices})
            print(f'{fold} time used: ', time.time() - start_time)

        # 保存每个 epoch 的 C-index
        pd.DataFrame(epoch_cindex_records).to_csv(
            f'../result/survival_epoch_cindex_{cancer}_fold{fold}.csv', index=False)

        # 保存测试集每个样本的预测详情
        risk_list, time_list, event_list = [], [], []
        with torch.no_grad():
            for data in test_dataloader:
                os_event, os_time, omics_data, _ = data
                input_x = [omics_data[key] for key in omics_data.keys()]
                risk = model(input_x, os_event.size(0), omics)
                risk_list.extend(risk.cpu().numpy().flatten())
                time_list.extend(os_time.cpu().numpy().flatten())
                event_list.extend(os_event.cpu().numpy().flatten())
        surv_df = pd.DataFrame({
            'risk_score': risk_list,
            'time': time_list,
            'event': event_list
        })
        surv_df.to_csv(f'../result/predictions/survival_predictions_{cancer}_fold{fold}.csv', index=False)

        best_c_indices.insert(0, cancer)
        pancancer_c_index.append(best_c_indices)

        del model, optimizer, train_dataloader, test_dataloader
        torch.cuda.empty_cache()

    pancancer_c_index = pd.DataFrame(pancancer_c_index,
                                     columns=['cancer', 'multiomics'])
    pancancer_c_index.to_csv(f'../result/all_pancancer_pretrain_cross_encoders_c_index_fold{fold}_all_omics.csv',
                             encoding='utf-8')


#   cancer classification
def train_classification(dataloader, model, epoch, cancer, fold, optimizer, omics, criterion):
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
            cancer_label = cancer_label.squeeze()

            input_x = [omics_data[key] for key in omics_data.keys()]

            classification_pred = model([input_x[0], input_x[1], input_x[3]], os_event.size(0), {'gex': 0, 'methy': 1, 'cna': 3})
            _, labels_pred = torch.max(classification_pred, 1)

            pred_loss = criterion(classification_pred, cancer_label)
            total_loss += pred_loss.item()
            loss = pred_loss

            embedding_tensor = model.cross_encoders.get_embedding(input_x, os_event.size(0), omics)
            pancancer_embedding = torch.concat((pancancer_embedding, embedding_tensor), dim=0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_samples += cancer_label.size(0)
            all_labels.extend(cancer_label.tolist())
            all_predictions.extend(labels_pred.tolist())

            tepoch.set_postfix(loss=pred_loss.item())

        acc = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='macro')
        recall = recall_score(all_labels, all_predictions, average='macro')
        f1 = f1_score(all_labels, all_predictions, average='macro')

        print('fold {} train:, Loss: {:.4f} Acc: {:.4f} Precision: {:.4f} Recall: {:.4f} F1: {:.4f}'
              .format(fold, total_loss / len(dataloader), acc, precision, recall, f1))

        # 保存训练集 embedding 和 labels
        torch.save(pancancer_embedding, f'../result/model/embeddings/train_classification_embedding_fold{fold}_epoch{epoch}.pt')
        torch.save(torch.tensor(all_labels), f'../result/model/embeddings/train_classification_labels_fold{fold}_epoch{epoch}.pt')


def test_classification(dataloader, model, epoch, cancer, fold, optimizer, omics, criterion):
    total_loss = 0
    model.eval()
    pancancer_embedding = torch.Tensor([])
    with torch.no_grad():
        with tqdm(dataloader, unit='batch') as tepoch:
            total_samples = 0
            all_labels = []
            all_predictions = []

            for batch, data in enumerate(tepoch):
                tepoch.set_description(f" Epoch {epoch}: ")
                os_event, os_time, omics_data, cancer_label = data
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
                all_predictions.extend(labels_pred.tolist())
                tepoch.set_postfix(loss=pred_loss.item())

            acc = accuracy_score(all_labels, all_predictions)
            precision = precision_score(all_labels, all_predictions, average='macro')
            recall = recall_score(all_labels, all_predictions, average='macro')
            f1 = f1_score(all_labels, all_predictions, average='macro')

            print('fold {} test:, Loss: {:.4f} Acc: {:.4f} Precision: {:.4f} Recall: {:.4f} F1: {:.4f}'.
                  format(fold, total_loss / len(dataloader), acc, precision, recall, f1))

            # 保存测试集预测详情
            pred_df = pd.DataFrame({
                'true_label': all_labels,
                'pred_label': all_predictions
            })
            pred_df.to_csv(f'../result/predictions/classification_predictions_fold{fold}_epoch{epoch}.csv', index=False)

            # 保存测试集 embedding
            torch.save(pancancer_embedding, f'../result/model/embeddings/test_classification_embedding_fold{fold}_epoch{epoch}.pt')
            torch.save(torch.tensor(all_labels), f'../result/model/embeddings/test_classification_labels_fold{fold}_epoch{epoch}.pt')

            return acc, precision, recall, f1


def TCGA_Dataset_classification(fold, epochs, pretrain_model_path, fixed, device_id):
    criterion = torch.nn.CrossEntropyLoss()

    train_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, train_index_path,
                                  fold + 1, )
    test_dataset = CancerDataset(omics_files, ['gex', 'methy', 'mut', 'cna'], clinical_file, test_index_path,
                                 fold + 1)

    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=64)
    task = {'output_dim': 32}

    model = DownStream_predictor(4, [6016, 6617, 4539, 7460], 64, [2048, 512],
                                 [512, 2048], pretrain_model_path, task, omics_data_type, fixed, omics, 0.01)

    param_groups = [
        {'params': model.cross_encoders.parameters(), 'lr': 0.00001},
        {'params': model.downstream_predictor.parameters(), 'lr': 0.0001},
    ]

    optimizer = torch.optim.Adam(param_groups)
    all_epoch_results = []
    for epoch in range(epochs):
        start_time = time.time()
        train_classification(train_dataloader, model, epoch, 'pancancer', fold, optimizer, omics, criterion)
        acc, precision, recall, f1 = test_classification(test_dataloader, model, epoch, 'pancancer', fold, optimizer, omics, criterion)
        all_epoch_results.append({
            'epoch': epoch,
            'fold': fold,
            'acc': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
        print(f'fold {fold} time used: ', time.time() - start_time)

    # 保存所有 epoch 的分类指标
    pd.DataFrame(all_epoch_results).to_csv(f'../result/classification_all_epochs_fold{fold}.csv', index=False)

    del model, optimizer, train_dataloader, test_dataloader


# 示例运行（保留原注释）
"""
#   multiprocessing pretrain_fold
def multiprocessing_train_fold(folds, function, func_args_list):
    processes = []
    for i in range(folds):
        p = mp.Process(target=function, args=func_args_list[i])
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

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

#   Pan-cancer survival
cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
survival_func_args = [(i, downstream_epochs, cancer_type_list, f'../result/model/model_dict/TCGA_pancancer_pretrain_model_fold{i}_dim64.pt',
                       False, device_ids[i]) for i in range(folds)]
multiprocessing_train_fold(folds, TCGA_Dataset_survival_prediction, survival_func_args)
"""

#   example of TMO-Net one fold training
TCGA_Dataset_classification(0, 20, f'../model/model_dict/TCGA_pancancer_pretrain_model_fold0_dim64.pt',  False, 0)
cancer_type_list = ['BLCA', 'BRCA', 'COAD', 'HNSC', 'KIRC', 'LIHC', 'LUAD', 'STAD']
TCGA_Dataset_survival_prediction(0, 2, cancer_type_list, f'../model/model_dictTCGA_pancancer_pretrain_model_fold0_dim64.pt', False, 0)
#TCGA_Dataset_pretrain(0, 200, None)