import random
from typing import List

import torch.nn as nn
import torch
import torch.nn.functional as F
from util.loss_function import KL_loss, reconstruction_loss, KL_divergence
from functools import reduce
import numpy as np
from model.pathway_modules import PathwayPriorEncoder


def reparameterize(mean, logvar):
    std = torch.exp(logvar / 2)
    epsilon = torch.randn_like(std)
    return epsilon * std + mean


def dfs_freeze(model):
    for name, child in model.named_children():
        for param in child.parameters():
            param.requires_grad = False
        dfs_freeze(child)


def un_dfs_freeze(model):
    for name, child in model.named_children():
        for param in child.parameters():
            param.requires_grad = True
        un_dfs_freeze(child)


def product_of_experts(mu_set_, log_var_set_):
    tmp = 0
    for i in range(len(mu_set_)):
        tmp += torch.div(1, torch.exp(log_var_set_[i]))

    poe_var = torch.div(1., tmp)
    poe_log_var = torch.log(poe_var)

    tmp = 0.
    for i in range(len(mu_set_)):
        tmp += torch.div(1., torch.exp(log_var_set_[i])) * mu_set_[i]
    poe_mu = poe_var * tmp
    return poe_mu, poe_log_var


class LinearLayer(nn.Module):
    def __init__(self,
                 input_x: int,
                 output_dim: int,
                 dropout: float = 0.2,
                 batchnorm: bool = False,
                 activation=None):
        super(LinearLayer, self).__init__()
        self.linear_layer = nn.Linear(input_x, output_dim)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.batchnorm = nn.BatchNorm1d(output_dim) if batchnorm else None

        self.activation = None
        if activation is not None:
            if activation == 'relu':
                self.activation = F.relu
            elif activation == 'sigmoid':
                self.activation = torch.sigmoid
            elif activation == 'tanh':
                self.activation = torch.tanh
            elif activation == 'leakyrelu':
                self.activation = torch.nn.LeakyReLU()

    def forward(self, input_x):
        x = self.linear_layer(input_x)
        if self.dropout is not None:
            x = self.dropout(x)
        if self.batchnorm is not None:
            x = self.batchnorm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class encoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dims, activation):
        super(encoder, self).__init__()
        self.FeatureEncoder = nn.ModuleList([LinearLayer(input_dim, hidden_dims[0],
                                                         batchnorm=True, activation=activation)])
        for i in range(len(hidden_dims) - 1):
            self.FeatureEncoder.append(LinearLayer(hidden_dims[i], hidden_dims[i+1],
                                                   batchnorm=True, activation=activation))

        self.mu_predictor = nn.Sequential(nn.Linear(hidden_dims[-1], latent_dim))

        self.log_var_predictor = nn.Sequential(nn.Linear(hidden_dims[-1], latent_dim))

    @staticmethod
    def reparameterize(mean, logvar):
        std = torch.exp(logvar / 2)  # in log-space, squareroot is divide by two
        epsilon = torch.randn_like(std)
        return epsilon * std + mean

    def forward(self, x):
        for layer in self.FeatureEncoder:
            x = layer(x)
        mu = self.mu_predictor(x)
        log_var = self.log_var_predictor(x)
        latent_z = self.reparameterize(mu, log_var)
        return latent_z, mu, log_var


class decoder(nn.Module):
    def __init__(self, latent_dim, output_dim, hidden_dims, activation):
        super(decoder, self).__init__()
        self.FeatureDecoder = nn.ModuleList([LinearLayer(latent_dim, hidden_dims[0],
                                                         dropout=0.1, batchnorm=True,
                                                         activation=activation)])
        for i in range(len(hidden_dims) - 1):
            self.FeatureDecoder.append(LinearLayer(hidden_dims[i], hidden_dims[i+1],
                                                   dropout=0.1, batchnorm=True,
                                                   activation=activation))

        self.ReconsPredictor = LinearLayer(hidden_dims[-1], output_dim)

    def forward(self, latent_z):
        for layer in self.FeatureDecoder:
            latent_z = layer(latent_z)
        DataRecons = self.ReconsPredictor(latent_z)
        return DataRecons

# ========== 通路聚合器 ==========
class PathwayAggregator(nn.Module):
    """将基因级别的特征聚合为通路级别的特征"""
    def __init__(self, latent_dim, pathway_gene_map, aggregation='mean'):
        super().__init__()
        self.latent_dim = latent_dim
        self.pathway_gene_map = pathway_gene_map   # dict: pathway_id -> list of gene indices
        self.aggregation = aggregation

    def forward(self, gene_embeddings):
        # gene_embeddings: [batch, num_genes, latent_dim]
        batch_size = gene_embeddings.shape[0]
        pathway_embs = []
        for genes in self.pathway_gene_map.values():
            if not genes:
                # 如果通路没有基因，用零向量填充
                pathway_embs.append(torch.zeros(batch_size, self.latent_dim, device=gene_embeddings.device))
                continue
            pathway_genes = gene_embeddings[:, genes, :]   # [batch, n_genes_in_path, latent_dim]
            if self.aggregation == 'mean':
                emb = pathway_genes.mean(dim=1)
            elif self.aggregation == 'max':
                emb = pathway_genes.max(dim=1)[0]
            else:
                emb = pathway_genes.mean(dim=1)
            pathway_embs.append(emb)
        return torch.stack(pathway_embs, dim=1)   # [batch, num_pathways, latent_dim]


class PathwayCrossAttentionLayer(nn.Module):
    def __init__(self, latent_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(latent_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, pathway_embeddings, attn_bias=None):
        """
        pathway_embeddings: [batch, num_pathways, latent_dim]
        attn_bias: [num_pathways, num_pathways] 或 [batch, num_pathways, num_pathways] 加到注意力分数上
        """
        # 如果提供了偏置，需要手动计算注意力（因为 nn.MultiheadAttention 的 attn_mask 不支持加性偏置？实际上 attn_mask 就是加性 mask）
        # 注意：attn_mask 的形状应为 (L, S) 或 (batch, L, S)，且会被加到注意力分数上。
        if attn_bias is not None:
            # attn_bias 需要 broadcast 到 batch 维度
            if attn_bias.dim() == 2:
                attn_bias = attn_bias.unsqueeze(0)  # [1, num_pathways, num_pathways]
            attn_output, attn_weights = self.multihead_attn(
                pathway_embeddings, pathway_embeddings, pathway_embeddings,
                attn_mask=attn_bias
            )
        else:
            attn_output, attn_weights = self.multihead_attn(
                pathway_embeddings, pathway_embeddings, pathway_embeddings
            )
        pathway_embeddings = self.norm(pathway_embeddings + self.dropout(attn_output))
        return pathway_embeddings, attn_weights


class TransformedNet(nn.Module):
    def __init__(self,
                 #  number of multimodal
                 modal_num: int,
                 #  multimodal dimension number list   modal_dim: list[int]
                 modal_dim: list[int],
                 #  dimension of latent representation
                 latent_dim:int,
                 #  dimension of encoder hidden layer
                 encoder_hidden_dims: list[int],
                 #  dimension of decoder hidden layer
                 decoder_hidden_dims: list[int],
                 #  distribution/reconstruct loss of each modality
                 omics_data_type: list[str],
                 # weight of kl loss
                 kl_loss_weight=float,
                 pretrain=False,
                 transformer_layers: int = 2,
                 transformer_heads: int = 8,
                 transformer_dim: int = 512,
                 use_moe: bool = False,  # 新增：是否使用MoE
                 num_experts: int = 3,  # 每个模态的专家数量
                 expert_hidden_dim: int = 128,
                 use_pathway_prior: bool = False,  # 新增
                 pathway_gene_map: dict = None,
                 pathway_relation_file=None,
                 pathway_ids=None,
                 pathway_attention_bias: torch.Tensor = None,
                 pathway_hierarchy_mask: torch.Tensor = None,
                 loss_weight_self=1.0,
             loss_weight_cross=0.1,
             loss_weight_infer=0.1,
             loss_weight_adv=0.01):
        super(TransformedNet, self).__init__()

        self.k = modal_num
        self.latent_dim = latent_dim
        self.encoders = nn.ModuleList(
            nn.ModuleList([encoder(modal_dim[i], latent_dim, encoder_hidden_dims, 'relu') for j in range(self.k)]) for i
            in range(self.k)
        )
        # self.encoders = nn.ModuleList([
        #     nn.ModuleList([
        #         encoder(modal_dim[j], latent_dim, encoder_hidden_dims, 'relu') for j in range(self.k)
        #     ]) for i in range(self.k)
        # ])
        # Transformer层用于跨模态交互
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=transformer_heads,
                dim_feedforward=transformer_dim,
                dropout=0.1,
                batch_first=True
            ) for _ in range(transformer_layers)
        ])
        self.self_decoders = nn.ModuleList([decoder(latent_dim, modal_dim[i], decoder_hidden_dims, 'relu') for i in range(self.k)])

        self.cross_decoders = nn.ModuleList([decoder(latent_dim, modal_dim[i], decoder_hidden_dims, 'relu') for i in range(self.k)])

        #   modality-invariant representation
        self.share_encoder = nn.Sequential(nn.Linear(latent_dim, latent_dim),
                                           nn.BatchNorm1d(latent_dim),
                                           nn.ReLU())
        # 模态特定的变换矩阵
        self.modal_transform = nn.ModuleList([
            nn.Linear(latent_dim, latent_dim) for _ in range(self.k)
        ])
        #   modal align
        self.discriminator = nn.Sequential(nn.Linear(latent_dim, 16),
                                           nn.BatchNorm1d(16),
                                           nn.ReLU(),
                                           nn.Linear(16, modal_num))

        #   infer modal and real modal align
        self.infer_discriminator = nn.ModuleList(nn.Sequential(nn.Linear(latent_dim, 16),
                                                               nn.BatchNorm1d(16),
                                                               nn.ReLU(),
                                                               nn.Linear(16, 2))
                                                 for i in range(self.k))
        self.use_pathway_prior = use_pathway_prior
        # 始终先初始化属性为 None
        self.pathway_gene_map = None
        self.pathway_encoder = None
        self.pathway_attn_bias = None
        self.pathway_hierarchy_mask = None
        self.loss_weight_self = loss_weight_self
        self.loss_weight_cross = loss_weight_cross
        self.loss_weight_infer = loss_weight_infer
        self.loss_weight_adv = loss_weight_adv
        if use_pathway_prior and pathway_gene_map is not None:
            self.pathway_gene_map = pathway_gene_map
            self.num_pathways = len(pathway_gene_map)
            self.pathway_attn_bias = pathway_attention_bias
            self.pathway_hierarchy_mask = pathway_hierarchy_mask
            self.pathway_encoder = PathwayPriorEncoder(
                num_genes=modal_dim[0],
                latent_dim=latent_dim,
                pathway_gene_map=pathway_gene_map,
                num_heads=transformer_heads,
                num_layers=2,
                dropout=0.1,
                attention_bias=pathway_attention_bias,
                hierarchy_mask=pathway_hierarchy_mask,
            )

        # ========== MoE 模块 ==========
        self.use_moe = use_moe
        self.num_experts = num_experts
        if self.use_moe:
            # 每个模态的专家网络列表：num_experts 个专家，每个专家是一个小型MLP
            self.experts = nn.ModuleList()
            self.gating_networks = nn.ModuleList()
            for i in range(self.k):
                # 专家网络：输入 latent_dim，输出 latent_dim
                expert_list = nn.ModuleList()
                for _ in range(num_experts):
                    expert = nn.Sequential(
                        nn.Linear(latent_dim, expert_hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(0.1),
                        nn.Linear(expert_hidden_dim, latent_dim)
                    )
                    expert_list.append(expert)
                self.experts.append(expert_list)

                # 门控网络：输入 latent_dim，输出 num_experts 维权重 (softmax)
                gate = nn.Sequential(
                    nn.Linear(latent_dim, expert_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(expert_hidden_dim, num_experts),
                    nn.Softmax(dim=-1)
                )
                self.gating_networks.append(gate)

        #   loss function hyperparameter
        self.loss_weight = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0], requires_grad=True)

        self.omics_data_type = omics_data_type

        self.kl_loss_weight = kl_loss_weight
        #   choose to freeze the parameters of TMO-Net
        if pretrain:
            dfs_freeze(self.encoders)

    def apply_moe(self, z: torch.Tensor, modal_id: int) -> torch.Tensor:
        """
        对模态 modal_id 的隐表示 z 应用 MoE，返回加权融合后的向量。
        z shape: (batch, latent_dim)
        """
        if not self.use_moe:
            return z
        # 获取门控权重
        gate_weights = self.gating_networks[modal_id](z)  # (batch, num_experts)
        # 计算每个专家的输出
        expert_outputs = []
        for expert in self.experts[modal_id]:
            expert_outputs.append(expert(z))  # 每个 (batch, latent_dim)
        # 堆叠: (batch, num_experts, latent_dim)
        expert_outputs = torch.stack(expert_outputs, dim=1)
        # 加权求和: (batch, latent_dim)
        weighted = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)
        return weighted

    def apply_pathway_prior(self, raw_expression: torch.Tensor, return_details: bool = False):
        """Encode expression into an interpretable pathway representation.

        Returns a sample-level pathway context. When ``return_details=True`` it also
        returns pathway weights, pathway embeddings, pathway attention and gene-level
        weights for downstream analysis.
        """
        if not self.use_pathway_prior or self.pathway_encoder is None:
            return (None, None) if return_details else None
        details = self.pathway_encoder(raw_expression, return_details=True)
        if return_details:
            return details["sample_context"], details
        return details["sample_context"]

    def get_pathway_details(self, raw_expression: torch.Tensor):
        """Public helper used by the pretraining exporter."""
        if not self.use_pathway_prior or self.pathway_encoder is None:
            return None
        return self.pathway_encoder(raw_expression, return_details=True)


    #   incomplete omics input
    def forward(self, input_x, omics):
        keys = omics.keys()
        values = list(omics.values())
        output = [[0 for _ in range(self.k)] for _ in range(self.k)]

        for (item, i) in enumerate(values):
            for j in range(self.k):
                output[i][j] = self.encoders[i][j](input_x[item])

            # 新增：Transformer变换阶段
        transformed_output = self.apply_transformer(output, omics)
        share_representation = self.share_representation(output, omics)

        return transformed_output, share_representation

    def apply_transformer(self, output, omics):
        """Apply cross-modality Transformer interaction to self-modal latent states.

        `output[source_modal][target_modal]` contains a VAE tuple
        ``(z, mu, log_var)``. Only the diagonal self-modal states are jointly
        transformed. A fresh nested list is returned; the caller's structure is not
        modified in-place.
        """
        values = list(omics.values())
        transformed_output = [list(row) for row in output]
        if not values:
            return transformed_output

        modal_tensors = []
        modal_ids = []
        for modal_id in values:
            cell = output[modal_id][modal_id]
            if not (
                isinstance(cell, (tuple, list))
                and len(cell) == 3
                and all(torch.is_tensor(x) for x in cell)
            ):
                continue
            z, _, _ = cell
            modal_tensors.append(self.modal_transform[modal_id](z).unsqueeze(1))
            modal_ids.append(modal_id)

        if not modal_tensors:
            return transformed_output

        combined = torch.cat(modal_tensors, dim=1)
        for layer in self.transformer_layers:
            combined = layer(combined)

        for position, modal_id in enumerate(modal_ids):
            _, original_mu, original_log_var = output[modal_id][modal_id]
            transformed_output[modal_id][modal_id] = (
                combined[:, position, :],
                original_mu,
                original_log_var,
            )
        return transformed_output


    def compute_generate_loss(self, input_x, batch_size, omics):
        values = list(omics.values())
        # mask_k = random.randint(0, self.k*5)
        mask_k = random.randint(0, self.k - 1)
        # 获取变换后的输出
        output = [[0 for _ in range(self.k)] for _ in range(self.k)]
        for (item, i) in enumerate(values):
            for j in range(self.k):
                output[i][j] = self.encoders[i][j](input_x[item])

            # 应用Transformer变换
        transformed_output = self.apply_transformer(output, omics)

        self_elbo = self.transformed_self_elbo([transformed_output[i][i] for i in range(self.k)], input_x, omics, mask_k)
        cross_elbo, cross_infer_dsc_loss = self.transformed_cross_elbo(transformed_output, input_x, batch_size, omics, mask_k)
        cross_infer_loss = self.cross_infer_loss(output, omics, mask_k)
        dsc_loss = self.adversarial_loss(batch_size, output, omics, mask_k)
        generate_loss = (self.loss_weight_self * self_elbo +
                 self.loss_weight_cross * cross_elbo +
                 self.loss_weight_infer * cross_infer_loss -
                 self.loss_weight_adv * (dsc_loss + cross_infer_dsc_loss))
        return generate_loss, self_elbo, cross_elbo, cross_infer_loss, dsc_loss

    def compute_dsc_loss(self, input_x, batch_size, omics):
        mask_k = random.randint(0, self.k - 1)
        values = list(omics.values())
        output = [[0 for i in range(self.k)] for j in range(self.k)]
        for (item, i) in enumerate(values):
            for j in range(self.k):
                output[i][j] = self.encoders[i][j](input_x[item])

        cross_elbo, cross_infer_dsc_loss = self.transformed_cross_elbo(output, input_x, batch_size, omics, mask_k)
        dsc_loss = self.adversarial_loss(batch_size, output, omics, mask_k)
        return cross_infer_dsc_loss, dsc_loss

    def share_representation(self, output, omics):
        values = omics.values()
        share_features = [self.share_encoder(output[i][i][1]) for i in values]
        return share_features

    def transformed_self_elbo(self, input_x, input_omic, omics, mask_k):
        self_vae_elbo = 0
        keys = omics.keys()
        values = list(omics.values())

        for item, i in enumerate(values):
            if i != mask_k:
                latent_z, mu, log_var = input_x[i]
                reconstruct_omic = self.self_decoders[i](latent_z)
                self_vae_elbo += (self.kl_loss_weight * KL_loss(mu, log_var, 1.0) +
                                  reconstruction_loss(input_omic[item], reconstruct_omic, 1.0, self.omics_data_type[i]))
        return self_vae_elbo

    def transformed_cross_elbo(self, input_x, input_omic, batch_size, omics, mask_k):
        cross_elbo = 0
        cross_infer_loss = 0
        cross_modal_KL_loss = 0
        cross_modal_dsc_loss = 0

        values = list(omics.values())
        for i in range(self.k):
            if i in values:
                real_latent_z, real_mu, real_log_var = input_x[i][i]
                mu_set = []
                log_var_set = []
                for j in range(self.k):
                    if (i != j) and (j in values) and (j != mask_k):
                        latent_z, mu, log_var = input_x[j][i]
                        mu_set.append(mu)
                        log_var_set.append(log_var)

                poe_mu, poe_log_var = product_of_experts(mu_set, log_var_set)
                poe_latent_z = reparameterize(poe_mu, poe_log_var)
                if i in values:
                    reconstruct_omic = self.self_decoders[i](poe_latent_z)

                    cross_elbo += (self.kl_loss_weight * KL_loss(poe_mu, poe_log_var, 1.0) +
                                   reconstruction_loss(input_omic[values.index(i)],
                                                       reconstruct_omic, 1.0, self.omics_data_type[i]))
                    cross_infer_loss += reconstruction_loss(real_mu, poe_mu, 1.0, 'gaussian')

                    cross_modal_KL_loss += KL_divergence(poe_mu, real_mu, poe_log_var, real_log_var)

                    real_modal = torch.ones(batch_size, dtype=torch.long, device=real_mu.device)
                    infer_modal = torch.zeros(batch_size, dtype=torch.long, device=real_mu.device)
                    pred_real_modal = self.infer_discriminator[i](real_mu)
                    pred_infer_modal = self.infer_discriminator[i](poe_mu)

                    cross_modal_dsc_loss += F.cross_entropy(pred_real_modal, real_modal, reduction='none')
                    cross_modal_dsc_loss += F.cross_entropy(pred_infer_modal, infer_modal, reduction='none')

        cross_modal_dsc_loss = cross_modal_dsc_loss.sum(0) / (self.k * batch_size)
        return cross_elbo + cross_infer_loss + self.kl_loss_weight * cross_modal_KL_loss, cross_modal_dsc_loss

    def cross_infer_loss(self, input_x, omics, mask_k):
        values = list(omics.values())
        latent_mu = [0 for i in range(len(input_x))]
        for i in range(self.k):
            if i in values:
                latent_mu[i] = input_x[i][i][1]
        infer_loss = 0
        for i in range(len(input_x)):
            if (i in values) and (i != mask_k):
                for j in range(len(input_x)):
                    if (i != j) and (j in values):
                        latent_z_infer, latent_mu_infer, _ = input_x[j][i]
                        infer_loss += reconstruction_loss(latent_mu_infer, latent_mu[i], 1.0, 'gaussian')
        return infer_loss / len(values)

    def adversarial_loss(self, batch_size, output, omics, mask_k):
        dsc_loss = 0
        values = list(omics.values())
        for i in range(self.k):
            if (i in values) and (i != mask_k):
                latent_z, mu, log_var = output[i][i]
                shared_fe = mu

                real_modal = torch.full((batch_size,), i, dtype=torch.long, device=shared_fe.device)
                pred_modal = self.discriminator(shared_fe)
                # print(i, pred_modal)
                dsc_loss += F.cross_entropy(pred_modal, real_modal, reduction='none')

        dsc_loss = dsc_loss.sum(0) / (self.k * batch_size)
        return dsc_loss

    @staticmethod
    def modal_contrastive_loss(modal_embeddings, temperature=0.1):
        """Multi-positive InfoNCE across modalities from the same patient.

        The concatenation is modality-major:
        ``[modality_0(all patients), modality_1(all patients), ...]``.
        Positive pairs therefore have indices ``m * batch_size + patient_id``.
        """
        if len(modal_embeddings) < 2:
            return modal_embeddings[0].new_tensor(0.0)

        batch_size = modal_embeddings[0].shape[0]
        num_modals = len(modal_embeddings)
        all_embeds = F.normalize(torch.cat(modal_embeddings, dim=0), dim=1)
        logits = torch.matmul(all_embeds, all_embeds.T) / temperature

        total = batch_size * num_modals
        eye = torch.eye(total, dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(eye, float("-inf"))

        patient_ids = torch.arange(batch_size, device=logits.device).repeat(num_modals)
        positive_mask = patient_ids[:, None].eq(patient_ids[None, :]) & (~eye)

        log_denominator = torch.logsumexp(logits, dim=1)
        positive_logits = logits.masked_fill(~positive_mask, float("-inf"))
        log_numerator = torch.logsumexp(positive_logits, dim=1)

        valid = torch.isfinite(log_numerator)
        if not valid.any():
            return logits.new_tensor(0.0)
        return -(log_numerator[valid] - log_denominator[valid]).mean()


    def get_embedding(self, input_x, batch_size, omics, raw_expression=None, return_modalities=False,return_attention=False):
        output, share_representation = self.forward(input_x, omics)
        modal_embeddings = []  # 存储每个模态的嵌入
        keys = list(omics.keys())
        values = list(omics.values())

        attn_weights_list = []

        for i in range(self.k):
            mu_set = []
            log_var_set = []
            for j in range(self.k):
                if (i != j) and (j in values):
                    latent_z, mu, log_var = output[j][i]
                    mu_set.append(mu)
                    log_var_set.append(log_var)
            poe_mu, poe_log_var = product_of_experts(mu_set, log_var_set)
            if i in values:
                _, omic_mu, omic_log_var = output[i][i]
                joint_mu = (omic_mu + poe_mu) / 2
            else:
                joint_mu = poe_mu

            if self.use_moe:
                joint_mu = self.apply_moe(joint_mu, i)
            modal_embeddings.append(joint_mu)

        # 通路增强（可选）
        if self.use_pathway_prior and raw_expression is not None:
            pathway_enhanced, pathway_details = self.apply_pathway_prior(
                raw_expression, return_details=True
            )
            if pathway_enhanced is not None:
                modal_embeddings.append(pathway_enhanced)
                attn_weights_list.append(pathway_details)
        embedding_tensor = torch.cat(modal_embeddings, dim=1)

        if return_modalities and return_attention:
            return embedding_tensor, modal_embeddings, attn_weights_list
        elif return_modalities:
            return embedding_tensor, modal_embeddings
        elif return_attention:
            return embedding_tensor, attn_weights_list
        else:
            return embedding_tensor

    def get_embedding_safe(self, input_x, raw_expression=None, return_modalities=False):
        """
        安全版本：仅使用自编码器 (i,i) 提取每个模态的隐表示。
        不进行跨模态编码或 Transformer 交互，避免维度错误。
        input_x: list of tensors, 顺序固定为 [gex, methy, mut, cna]（与 modal_dim 顺序一致）
        """
        modal_embeddings = []
        for i in range(self.k):
            # 只使用自编码器 (i,i)
            _, mu, _ = self.encoders[i][i](input_x[i])
            modal_embeddings.append(mu)

        # 通路增强（如果启用）
        if self.use_pathway_prior and raw_expression is not None:
            pathway_enhanced = self.apply_pathway_prior(raw_expression)
            if pathway_enhanced is not None:
                modal_embeddings.append(pathway_enhanced)

        embedding_tensor = torch.cat(modal_embeddings, dim=1)
        if return_modalities:
            return embedding_tensor, modal_embeddings
        else:
            return embedding_tensor


    def cross_modal_generation(self, input_x, omics):
        values = list(omics.values())

        output = [[0 for _ in range(self.k)] for _ in range(self.k)]
        for (item, i) in enumerate(values):
            for j in range(self.k):
                output[i][j] = self.encoders[i][j](input_x[item])

        reconstruct_omics = []
        for i in range(self.k):
            if i in values:
                real_latent_z, real_mu, real_log_var = output[i][i]
                reconstruct_self_omic = self.self_decoders[i](real_latent_z)
                reconstruct_omics.append(reconstruct_self_omic)

            else:
                mu_set = []
                log_var_set = []
                for j in range(self.k):
                    if (i != j) and (j in values):
                        latent_z, mu, log_var = output[j][i]
                        mu_set.append(mu)
                        log_var_set.append(log_var)

                poe_mu, poe_log_var = product_of_experts(mu_set, log_var_set)
                poe_latent_z = reparameterize(poe_mu, poe_log_var)
                reconstruct_cross_omic = self.self_decoders[i](poe_latent_z)
                reconstruct_omics.append(reconstruct_cross_omic)

        return reconstruct_omics


    @torch.no_grad()
    def infer_missing_modality(self, input_x, batch_size, omics, target):
        """Infer one target modality from the supplied source modalities.

        Parameters
        ----------
        input_x:
            Source tensors ordered according to ``omics`` insertion order.
        omics:
            Mapping such as ``{"methy": 1, "mut": 2, "cna": 3}``.
        target:
            Target modality name (``gex``, ``methy``, ``mut`` or ``cna``) or
            its integer index.

        Returns
        -------
        torch.Tensor
            Reconstructed target matrix. Mutation output is returned as sigmoid
            probabilities; continuous modalities are returned on their decoder scale.
        """
        name_to_index = {"gex": 0, "methy": 1, "mut": 2, "cna": 3}
        target_index = name_to_index[target] if isinstance(target, str) else int(target)
        if target_index in set(omics.values()):
            raise ValueError(
                f"Target modality {target!r} is present in source omics; remove it "
                "to evaluate genuine missing-modality inference."
            )
        reconstructed = self.cross_modal_generation(input_x, omics)
        target_output = reconstructed[target_index]
        if target_index == 2:
            target_output = torch.sigmoid(target_output)
        return target_output





    @staticmethod
    def contrastive_loss(embeddings, labels, margin=1.0, distance='euclidean'):

        if distance == 'euclidean':
            distances = torch.cdist(embeddings, embeddings)
        elif distance == 'cosine':
            normed_embeddings = F.normalize(embeddings, p=2, dim=1)
            distances = 1 - torch.mm(normed_embeddings, normed_embeddings.transpose(0, 1))
        else:
            raise ValueError(f"Unknown distance type: {distance}")

        labels_matrix = labels.view(-1, 1) == labels.view(1, -1)

        positive_pair_distances = distances * labels_matrix.float()
        negative_pair_distances = distances * (1 - labels_matrix.float())

        positive_loss = positive_pair_distances.sum() / labels_matrix.float().sum()
        negative_loss = F.relu(margin - negative_pair_distances).sum() / (1 - labels_matrix.float()).sum()

        return positive_loss + negative_loss


class TransformedDownStreamPredictor(nn.Module):
    def __init__(
        self,
        modal_num,
        modal_dim,
        latent_dim,
        encoder_hidden_dim,
        decoder_hidden_dim,
        pretrain_model_path,
        task,
        omics_data_type,
        fixed,
        omics,
        kl_loss_weight,
        use_moe=False,
        num_experts=3,
        expert_hidden_dim=128,
        use_pathway_prior=False,
        pathway_gene_map=None,
        pathway_relation_file=None,
        pathway_ids=None,
        pathway_attention_bias=None,
        pathway_hierarchy_mask=None,
    ):
        super().__init__()
        self.k = modal_num
        self.latent_dim = latent_dim
        self.use_pathway_prior = use_pathway_prior

        self.cross_encoders = TransformedNet(
            modal_num,
            modal_dim,
            latent_dim,
            encoder_hidden_dim,
            decoder_hidden_dim,
            omics_data_type,
            kl_loss_weight,
            use_moe=use_moe,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            use_pathway_prior=use_pathway_prior,
            pathway_gene_map=pathway_gene_map,
            pathway_attention_bias=pathway_attention_bias,
            pathway_hierarchy_mask=pathway_hierarchy_mask,
        )

        if pretrain_model_path:
            print(f"load pretrain model: {pretrain_model_path}")
            checkpoint = torch.load(pretrain_model_path, map_location="cpu")
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            current = self.cross_encoders.state_dict()
            compatible = {
                key.replace("module.", ""): value
                for key, value in checkpoint.items()
                if key.replace("module.", "") in current
                and current[key.replace("module.", "")].shape == value.shape
            }
            missing, unexpected = self.cross_encoders.load_state_dict(compatible, strict=False)
            print(
                f"loaded {len(compatible)} tensors; "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            )

        embedding_dim = latent_dim * modal_num
        if use_pathway_prior and pathway_gene_map is not None:
            embedding_dim += latent_dim

        output_dim = int(task["output_dim"])
        self.downstream_predictor = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

        omics_values = set(omics.values())
        for source_modal in range(self.k):
            if source_modal not in omics_values:
                dfs_freeze(self.cross_encoders.encoders[source_modal])

        if fixed:
            dfs_freeze(self.cross_encoders)

    def un_dfs_freeze_encoder(self):
        un_dfs_freeze(self.cross_encoders)

    def get_embedding(
        self,
        input_x,
        batch_size,
        omics,
        raw_expression=None,
        return_modalities=False,
        return_attention=False,
    ):
        return self.cross_encoders.get_embedding(
            input_x,
            batch_size,
            omics,
            raw_expression=raw_expression,
            return_modalities=return_modalities,
            return_attention=return_attention,
        )

    def forward(self, input_x, batch_size, omics, raw_expression=None):
        multi_representation = self.cross_encoders.get_embedding(
            input_x,
            batch_size,
            omics,
            raw_expression=raw_expression,
        )
        return self.downstream_predictor(multi_representation)


class SNN_block(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SNN_block, self).__init__()
        self.snn_block = nn.Sequential(nn.Linear(input_dim, output_dim),
                                       nn.BatchNorm1d(output_dim),
                                       nn.ReLU())

    def forward(self, input_x):
        return self.snn_block(input_x)


class SNN_encoder(nn.Module):
    def __init__(self, model_dim, hidden_dim, latent_dim):
        super(SNN_encoder, self).__init__()
        self.fc1 = nn.Sequential(nn.Linear(model_dim, hidden_dim[0]),
                                 nn.BatchNorm1d(hidden_dim[0]),
                                 nn.ReLU())
        self.encoders = nn.ModuleList(
            [SNN_block(hidden_dim[i], hidden_dim[i + 1]) for i in range(0, len(hidden_dim) - 1)])
        self.fc2 = nn.Linear(hidden_dim[-1], latent_dim)

    def forward(self, input_x):
        x = self.fc1(input_x)
        for snn_block in self.encoders:
            x = snn_block(x)
        x = self.fc2(x)
        return x


class PanCancer_SNN_predictor(nn.Module):
    def __init__(self, modal_num, model_dim, hidden_dim, latent_dim, task):
        super(PanCancer_SNN_predictor, self).__init__()
        self.modal_num = modal_num
        self.omics_encoders = nn.ModuleList(
            [SNN_encoder(model_dim[i], hidden_dim, latent_dim) for i in range(modal_num)])

        self.predictor = nn.Sequential(nn.Linear(modal_num * latent_dim, 64),
                                       nn.BatchNorm1d(64),
                                       nn.ReLU(),
                                       nn.Linear(64, task['output_dim']))

    def forward(self, input_x):
        output = [torch.Tensor([]) for i in range(self.modal_num)]

        for i in range(self.modal_num):
            output[i] = self.omics_encoders[i](input_x[i])
        embedding_tensor = torch.Tensor([])
        for i in range(self.modal_num):
            embedding = output[i]
            embedding_tensor = torch.concat((embedding_tensor, embedding), dim=1)
        output = self.predictor(embedding_tensor)
        return output


class DualAutoEncoder(nn.Module):
    def __init__(self, input_dims_a, input_dims_b, hidden_dims, latent_dim):
        super(DualAutoEncoder, self).__init__()

        # Encoder for Modality A
        self.encoderA = nn.Sequential(
            nn.Linear(input_dims_a, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], latent_dim)
        )

        # Decoder for Modality A
        self.decoderA = nn.Sequential(
            nn.Linear(latent_dim, hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], input_dims_a)
        )

        # Encoder for Modality B
        self.encoderB = nn.Sequential(
            nn.Linear(input_dims_b, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], latent_dim)
        )

        # Decoder for Modality B
        self.decoderB = nn.Sequential(
            nn.Linear(latent_dim, hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], input_dims_b)
        )

    def forward(self, x_a, x_b):
        # Encode inputs from both modalities
        z_a = self.encoderA(x_a)
        z_b = self.encoderB(x_b)

        # Decode into both modalities from each latent representation
        recon_a_from_a = self.decoderA(z_a)
        recon_b_from_a = self.decoderB(z_a)
        recon_a_from_b = self.decoderA(z_b)
        recon_b_from_b = self.decoderB(z_b)

        recon_a_loss = reconstruction_loss(x_a, recon_a_from_a, 1, 'gaussian') + reconstruction_loss(x_a, recon_a_from_b, 1, 'gaussian')
        recon_b_loss = reconstruction_loss(x_b, recon_b_from_b, 1, 'gaussian') + reconstruction_loss(x_b, recon_b_from_a, 1, 'gaussian')

        return recon_a_from_a, recon_b_from_a, recon_a_from_b, recon_b_from_b, recon_a_loss, recon_b_loss


def calculate_r_squared_torch(y_true, y_pred):
    # 计算总平方和 (TSS)
    tss = torch.sum((y_true - torch.mean(y_true, axis=0))**2, axis=0)
    # 计算残差平方和 (RSS)
    rss = torch.sum((y_true - y_pred)**2, axis=0)
    # 计算R平方值
    r_squared = 1 - (rss / tss)
    return r_squared


def calc_frac(x1_mat, x2_mat):  # function to calculate FOSCTTM values
    nsamp = x1_mat.shape[0]
    total_count = nsamp * (nsamp - 1)
    rank = 0
    for row_idx in range(nsamp):
        euc_dist = np.sqrt(np.sum(np.square(np.subtract(x1_mat[row_idx, :], x2_mat)), axis=1))
        true_nbr = euc_dist[row_idx]
        sort_euc_dist = sorted(euc_dist)
        rank += sort_euc_dist.index(true_nbr)

    frac = float(rank) / total_count
    return frac

def r_squared_pytorch(y_actual, y_predicted):
    # Ensure the input tensors are of correct shape
    if y_actual.shape != y_predicted.shape:
        raise ValueError("Shapes of y_actual and y_predicted do not match.")

    # Calculate the mean of the observed values for each dimension
    y_mean = y_actual.mean(dim=0)

    # Calculate the total sum of squares (SS_tot) for each dimension
    ss_tot = ((y_actual - y_mean) ** 2).sum(dim=0)

    # Calculate the residual sum of squares (SS_res) for each dimension
    ss_res = ((y_actual - y_predicted) ** 2).sum(dim=0)

    # Calculate the R^2 value for each dimension
    r2_values = 1 - (ss_res / ss_tot)

    return r2_values


def cosine_similarity_rows_tensor(A, B):
    # Calculate the dot product between corresponding rows of A and B
    dot_product = torch.sum(A * B, dim=1)

    # Calculate the L2 norm for A and B
    norm_A = torch.norm(A, dim=1)
    norm_B = torch.norm(B, dim=1)

    # Calculate the cosine similarity for corresponding rows
    cosine_sim = dot_product / (norm_A * norm_B)

    return cosine_sim


def corrected_pearson_correlation_rows_tensor(A, B):
    # Calculate means of A and B
    mean_A = torch.mean(A, dim=1, keepdim=True)
    mean_B = torch.mean(B, dim=1, keepdim=True)

    # Calculate the covariance between A and B
    covariance = torch.sum((A - mean_A) * (B - mean_B), dim=1) / (A.shape[1] - 1)

    # Calculate the standard deviations of A and B
    std_A = torch.std(A, dim=1, unbiased=True)
    std_B = torch.std(B, dim=1, unbiased=True)

    # Calculate the Pearson correlation coefficient for corresponding rows
    correlation = covariance / (std_A * std_B)

    return correlation


class DependencyPredictor(nn.Module):
    """Predict gene dependency from a patient/cell-line embedding and gene fingerprint.

    The regression head is created in ``__init__`` so all parameters are visible to the
    optimizer. Fingerprints can be supplied directly or selected by ``gene_idx`` from a
    registered matrix.
    """

    def __init__(
        self,
        pretrained_net: TransformedNet,
        fingerprint_dim: int = 3115,
        hidden_dims: List[int] = (256, 128),
        gene_fingerprint_matrix: torch.Tensor = None,
        freeze_feature_extractor: bool = True,
    ):
        super().__init__()
        self.feature_extractor = pretrained_net
        if freeze_feature_extractor:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.fingerprint_dim = int(fingerprint_dim)
        pathway_extra = (
            pretrained_net.latent_dim
            if pretrained_net.use_pathway_prior and pretrained_net.pathway_encoder is not None
            else 0
        )
        self.sample_feat_dim = pretrained_net.latent_dim * pretrained_net.k + pathway_extra
        total_dim = self.sample_feat_dim + self.fingerprint_dim

        self.regressor = nn.Sequential(
            nn.Linear(total_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dims[1], 1),
        )

        if gene_fingerprint_matrix is not None:
            matrix = torch.as_tensor(gene_fingerprint_matrix, dtype=torch.float32)
            if matrix.ndim != 2 or matrix.shape[1] != self.fingerprint_dim:
                raise ValueError(
                    f"Fingerprint matrix must be [n_genes, {self.fingerprint_dim}], "
                    f"received {tuple(matrix.shape)}"
                )
            self.register_buffer("gene_fingerprint_matrix", matrix)
        else:
            self.gene_fingerprint_matrix = None

    def forward(
        self,
        input_x,
        batch_size,
        omics,
        raw_expression=None,
        gene_fingerprints=None,
        gene_idx=None,
    ):
        sample_emb = self.feature_extractor.get_embedding(
            input_x,
            batch_size,
            omics,
            raw_expression=raw_expression,
        )

        if gene_fingerprints is None:
            if gene_idx is None or self.gene_fingerprint_matrix is None:
                raise ValueError(
                    "Provide gene_fingerprints directly, or provide gene_idx after "
                    "constructing the model with gene_fingerprint_matrix."
                )
            gene_fingerprints = self.gene_fingerprint_matrix[gene_idx.long()]

        gene_fingerprints = gene_fingerprints.to(
            device=sample_emb.device,
            dtype=sample_emb.dtype,
        )
        if gene_fingerprints.ndim == 1:
            gene_fingerprints = gene_fingerprints.unsqueeze(0)
        if gene_fingerprints.shape[0] != sample_emb.shape[0]:
            raise ValueError(
                f"Fingerprint batch {gene_fingerprints.shape[0]} does not match "
                f"sample batch {sample_emb.shape[0]}"
            )

        combined = torch.cat([sample_emb, gene_fingerprints], dim=1)
        return self.regressor(combined).reshape(-1)

