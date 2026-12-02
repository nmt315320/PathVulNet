import random
import torch.nn as nn
import torch
import torch.nn.functional as F
from util.loss_function import KL_loss, reconstruction_loss, KL_divergence
from functools import reduce
import numpy as np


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
        std = torch.exp(logvar / 2)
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


class PathwayAggregator(nn.Module):
    def __init__(self, latent_dim, pathway_gene_map, aggregation='mean'):
        super().__init__()
        self.latent_dim = latent_dim
        self.pathway_gene_map = pathway_gene_map
        self.aggregation = aggregation

    def forward(self, gene_embeddings):
#        print(f"PathwayAggregator input shape: {gene_embeddings.shape}")  # 应为 [batch,## n_genes, latent_dim]
        n_genes = gene_embeddings.shape[1]
        for genes in self.pathway_gene_map.values():
           if genes and max(genes) >= n_genes:
            raise ValueError(f"基因索引 {max(genes)} 超出范围 (0-{n_genes-1})")
        batch_size = gene_embeddings.shape[0]
        pathway_embs = []
        for genes in self.pathway_gene_map.values():
            if not genes:
                pathway_embs.append(torch.zeros(batch_size, self.latent_dim, device=gene_embeddings.device))
                continue
            pathway_genes = gene_embeddings[:, genes, :]
            if self.aggregation == 'mean':
                emb = pathway_genes.mean(dim=1)
            elif self.aggregation == 'max':
                emb = pathway_genes.max(dim=1)[0]
            else:
                emb = pathway_genes.mean(dim=1)
            pathway_embs.append(emb)
        return torch.stack(pathway_embs, dim=1)


class PathwayCrossAttentionLayer(nn.Module):
    def __init__(self, latent_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(latent_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, pathway_embeddings, attn_bias=None):
        if attn_bias is not None:
            if attn_bias.dim() == 2:
                attn_bias = attn_bias.unsqueeze(0)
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


class ConditionalVAE(nn.Module):
    """条件变分自编码器，用于以条件模态生成目标模态"""
    def __init__(self, cond_dim, target_dim, hidden_dims=[512, 256], latent_dim=64, dropout=0.1):
        super(ConditionalVAE, self).__init__()
        self.cond_dim = cond_dim
        self.target_dim = target_dim
        self.latent_dim = latent_dim

        # 编码器：输入 target + cond -> mu, log_var
        encoder_input_dim = target_dim + cond_dim
        encoder_layers = []
        prev_dim = encoder_input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim * 2))
        self.encoder = nn.Sequential(*encoder_layers)

        # 解码器：输入 z + cond -> recon_target
        decoder_input_dim = latent_dim + cond_dim
        decoder_layers = []
        prev_dim = decoder_input_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            decoder_layers.append(nn.BatchNorm1d(h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(prev_dim, target_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, target, cond):
        x = torch.cat([target, cond], dim=1)
        params = self.encoder(x)
        mu, log_var = params.chunk(2, dim=1)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond):
        x = torch.cat([z, cond], dim=1)
        return self.decoder(x)

    def forward(self, target, cond):
        mu, log_var = self.encode(target, cond)
        z = self.reparameterize(mu, log_var)
        recon = self.decode(z, cond)
        return recon, mu, log_var

    def generate(self, cond):
        batch_size = cond.size(0)
        z = torch.randn(batch_size, self.latent_dim, device=cond.device)
        return self.decode(z, cond)


class TransformedNet(nn.Module):
    def __init__(self,
                 modal_num: int,
                 modal_dim: list[int],
                 latent_dim: int,
                 encoder_hidden_dims: list[int],
                 decoder_hidden_dims: list[int],
                 omics_data_type: list[str],
                 kl_loss_weight: float,
                 pretrain: bool = False,
                 transformer_layers: int = 2,
                 transformer_heads: int = 8,
                 transformer_dim: int = 512,
                 use_moe: bool = False,
                 num_experts: int = 3,
                 expert_hidden_dim: int = 128,
                 use_pathway_prior: bool = False,
                 pathway_gene_map: dict = None,
                 pathway_relation_file=None,
                 pathway_ids=None,
                 pathway_attention_bias: torch.Tensor = None,
                 loss_weight_self: float = 1.0,
                 loss_weight_cross: float = 0.1,
                 loss_weight_infer: float = 0.1,
                 loss_weight_adv: float = 0.01,
                 use_conditional_vae: bool = False):
        super(TransformedNet, self).__init__()

        self.k = modal_num
        self.latent_dim = latent_dim
        self.encoders = nn.ModuleList(
            nn.ModuleList([encoder(modal_dim[i], latent_dim, encoder_hidden_dims, 'relu') for j in range(self.k)]) for i in
            range(self.k))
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
        self.share_encoder = nn.Sequential(nn.Linear(latent_dim, latent_dim),
                                           nn.BatchNorm1d(latent_dim),
                                           nn.ReLU())
        self.modal_transform = nn.ModuleList([nn.Linear(latent_dim, latent_dim) for _ in range(self.k)])
        self.discriminator = nn.Sequential(nn.Linear(latent_dim, 16),
                                           nn.BatchNorm1d(16),
                                           nn.ReLU(),
                                           nn.Linear(16, modal_num))
        self.infer_discriminator = nn.ModuleList(
            nn.Sequential(nn.Linear(latent_dim, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 2))
            for _ in range(self.k))

        # 通路先验
        self.use_pathway_prior = use_pathway_prior
# 不要预先设置 pathway_attn_bias，等条件分支内再决定
        self.pathway_gene_map = None
        self.pathway_aggregator = None
        self.pathway_cross_attention = None
        self.pathway_to_gene = None

        if use_pathway_prior and pathway_gene_map is not None:
          self.pathway_gene_map = pathway_gene_map
          self.num_pathways = len(pathway_gene_map)
          self.pathway_aggregator = PathwayAggregator(latent_dim, pathway_gene_map, aggregation='mean')
          self.pathway_cross_attn = PathwayCrossAttentionLayer(latent_dim, transformer_heads, 0.1)
    # ✅ 仅在需要时注册 buffer，此时属性还不存在，不会冲突
          if pathway_attention_bias is not None:
              self.register_buffer('pathway_attn_bias', pathway_attention_bias)
          else:
              self.pathway_attn_bias = None
          self.pathway_to_gene = nn.Linear(latent_dim, latent_dim)
        else:
          self.pathway_aggregator = None
          self.pathway_attn_bias = None   # 未启用时设置为 None

        # MoE
        self.use_moe = use_moe
        self.num_experts = num_experts
        if self.use_moe:
            self.experts = nn.ModuleList()
            self.gating_networks = nn.ModuleList()
            for i in range(self.k):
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
                gate = nn.Sequential(
                    nn.Linear(latent_dim, expert_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(expert_hidden_dim, num_experts),
                    nn.Softmax(dim=-1)
                )
                self.gating_networks.append(gate)

        # CVAE
        self.use_conditional_vae = use_conditional_vae
        if self.use_conditional_vae:
            self.cvae_models = nn.ModuleDict()
            for i in range(self.k):
                cond_dim = latent_dim
                target_dim = modal_dim[i]
                self.cvae_models[str(i)] = ConditionalVAE(
                    cond_dim=cond_dim,
                    target_dim=target_dim,
                    hidden_dims=[512, 256],
                    latent_dim=latent_dim,
                    dropout=0.1
                )

        self.loss_weight_self = loss_weight_self
        self.loss_weight_cross = loss_weight_cross
        self.loss_weight_infer = loss_weight_infer
        self.loss_weight_adv = loss_weight_adv
        self.omics_data_type = omics_data_type
        self.kl_loss_weight = kl_loss_weight

        if pretrain:
            dfs_freeze(self.encoders)

    def apply_moe(self, z: torch.Tensor, modal_id: int) -> torch.Tensor:
        if not self.use_moe:
            return z
        gate_weights = self.gating_networks[modal_id](z)
        expert_outputs = []
        for expert in self.experts[modal_id]:
            expert_outputs.append(expert(z))
        expert_outputs = torch.stack(expert_outputs, dim=1)
        weighted = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)
        return weighted

    def apply_pathway_prior(self, raw_expression: torch.Tensor) -> torch.Tensor:
    # 先检查条件
        if not self.use_pathway_prior or self.pathway_aggregator is None:
          return None
        if raw_expression is None:
          return None
    
    # 创建投影层（如果不存在）
        if not hasattr(self, 'expr_projection'):
        # 输入形状: [batch, n_genes]，输出每个基因的 latent_dim 表示
        # 使用 Linear(1, latent_dim) 对每个基因独立处理
          self.expr_projection = nn.Linear(1, self.latent_dim).to(raw_expression.device)
    
    # raw_expression: [batch, n_genes] -> [batch, n_genes, 1] -> [batch, n_genes, latent_dim]
        gene_emb = self.expr_projection(raw_expression.unsqueeze(-1))   # 正确得到 [batch, n_genes, latent_dim]
    
    # 聚合为通路级表示
        pathway_emb = self.pathway_aggregator(gene_emb)   # [batch, num_pathways, latent_dim]
    
    # 应用通路间交叉注意力（如果提供了偏置）
        if self.pathway_attn_bias is not None:
        # 确保形状匹配
          assert pathway_emb.shape[1] == self.pathway_attn_bias.shape[0], \
            f"Pathway count mismatch: {pathway_emb.shape[1]} vs {self.pathway_attn_bias.shape[0]}"
          pathway_emb, _ = self.pathway_cross_attn(pathway_emb, attn_bias=self.pathway_attn_bias)
    
    # 将通路级表示聚合成样本级向量（例如取所有通路的均值）
        enhanced = pathway_emb.mean(dim=1)   # [batch, latent_dim]
        return enhanced

    def forward(self, input_x, omics):
        keys = omics.keys()
        values = list(omics.values())
        output = [[0 for _ in range(self.k)] for _ in range(self.k)]
        for (item, i) in enumerate(values):
            for j in range(self.k):
                output[i][j] = self.encoders[i][j](input_x[item])
        transformed_output = self.apply_transformer(output, omics)
        share_representation = self.share_representation(output, omics)
        return transformed_output, share_representation

    def apply_transformer(self, output, omics):
        values = list(omics.values())
        if not values:
            return output
        transformed_output = []
        for i in range(self.k):
            row = []
            for j in range(self.k):
                row.append(output[i][j])
            transformed_output.append(row)
        modal_tensors = []
        modal_ids = []
        for i in values:
            cell = output[i][i]
            if (isinstance(cell, (tuple, list)) and len(cell) == 3 and all(isinstance(x, torch.Tensor) for x in cell)):
                z, mu, log_var = cell
                transformed_z = self.modal_transform[i](z)
                modal_tensors.append(transformed_z.unsqueeze(1))
                modal_ids.append(i)
        if not modal_tensors:
            return transformed_output
        combined = torch.cat(modal_tensors, dim=1)
        for layer in self.transformer_layers:
            combined = layer(combined)
        for idx, modal_id in enumerate(modal_ids):
            new_z = combined[:, idx, :]
            original_z, original_mu, original_log_var = output[modal_id][modal_id]
            transformed_output[modal_id][modal_id] = (new_z, original_mu, original_log_var)
        return transformed_output

    def compute_generate_loss(self, input_x, batch_size, omics):
        values = list(omics.values())
        mask_k = 10  # 保持原样，可优化
        output = [[0 for _ in range(self.k)] for _ in range(self.k)]
        for (item, i) in enumerate(values):
            for j in range(self.k):
                output[i][j] = self.encoders[i][j](input_x[item])
        transformed_output = self.apply_transformer(output, omics)
        self_elbo = self.transformed_self_elbo([transformed_output[i][i] for i in range(self.k)], input_x, omics, mask_k)
        cross_elbo, cross_infer_dsc_loss = self.transformed_cross_elbo(transformed_output, input_x, batch_size, omics, mask_k)
        cross_infer_loss = self.cross_infer_loss(output, omics, mask_k)
        dsc_loss = self.adversarial_loss(batch_size, output, omics, mask_k)
        # CVAE 损失
        cvae_loss = 0.0
        if self.use_conditional_vae:
            for target_id in values:
                cond = self._get_condition_embedding(input_x, target_id, omics)
                target_data = input_x[values.index(target_id)]
                recon, mu, log_var = self.cvae_models[str(target_id)](target_data, cond)
                rec_loss = reconstruction_loss(target_data, recon, 1.0, self.omics_data_type[target_id])
                kl_loss = KL_loss(mu, log_var, 1.0)
                cvae_loss += rec_loss + self.kl_loss_weight * kl_loss
        generate_loss = (self.loss_weight_self * self_elbo +
                         self.loss_weight_cross * cross_elbo +
                         self.loss_weight_infer * cross_infer_loss * cross_infer_loss -
                         self.loss_weight_adv * (dsc_loss + cross_infer_dsc_loss) +
                         cvae_loss)
        return generate_loss, self_elbo, cross_elbo, cross_infer_loss, dsc_loss

    def compute_dsc_loss(self, input_x, batch_size, omics):
        mask_k = random.randint(0, self.k*5)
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
                                   reconstruction_loss(input_omic[values.index(i)], reconstruct_omic, 1.0, self.omics_data_type[i]))
                    cross_infer_loss += reconstruction_loss(real_mu, poe_mu, 1.0, 'gaussian')
                    cross_modal_KL_loss += KL_divergence(poe_mu, real_mu, poe_log_var, real_log_var)
                    # 在循环内部，创建 real_modal 和 infer_modal 之前获取设备
                    device = real_mu.device   # 或 mu.device
                    real_modal = torch.tensor([1 for j in range(batch_size)], device=device)
                    infer_modal = torch.tensor([0 for j in range(batch_size)], device=device)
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
                # 在 adversarial_loss 方法中
                device = shared_fe.device
                real_modal = torch.tensor([i for j in range(batch_size)], device=device)
                pred_modal = self.discriminator(shared_fe)
                dsc_loss += F.cross_entropy(pred_modal, real_modal, reduction='none')
        dsc_loss = dsc_loss.sum(0) / (self.k * batch_size)
        return dsc_loss

    def get_embedding(self, input_x, batch_size, omics, raw_expression=None, return_modalities=False, return_attention=False):
        output, share_representation = self.forward(input_x, omics)
        modal_embeddings = []
        keys = list(omics.keys())
        values = list(omics.values())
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
        if self.use_pathway_prior and raw_expression is not None:
            pathway_enhanced = self.apply_pathway_prior(raw_expression)
            if pathway_enhanced is not None:
                modal_embeddings.append(pathway_enhanced)
        embedding_tensor = torch.cat(modal_embeddings, dim=1)
        attn_weights = None
        if return_attention:
            pass
        if return_modalities:
            return embedding_tensor, modal_embeddings,attn_weights
        else:
            return embedding_tensor
        if return_modalities:
            if return_attention:
               return embedding_tensor, modal_embeddings, attn_weights
            else:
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

    def conditional_generate(self, input_x, target_modal_id, omics):
        if not self.use_conditional_vae or str(target_modal_id) not in self.cvae_models:
            return None
        cond_emb = self._get_condition_embedding(input_x, target_modal_id, omics)
        generated = self.cvae_models[str(target_modal_id)].generate(cond_emb)
        return generated

    def _get_condition_embedding(self, input_x, target_modal_id, omics):
        output, _ = self.forward(input_x, omics)
        values = list(omics.values())
        mu_set = []
        for i in range(self.k):
            if i != target_modal_id and i in values:
                _, mu, _ = output[i][i]
                mu_set.append(mu)
        if not mu_set:
            batch_size = input_x[0].size(0)
            return torch.zeros(batch_size, self.latent_dim, device=input_x[0].device)
        poe_mu, _ = product_of_experts(mu_set, [torch.zeros_like(m) for m in mu_set])
        return poe_mu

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

    @staticmethod
    def modal_contrastive_loss(modal_embeddings, temperature=0.1):
        if len(modal_embeddings) < 2:
            return torch.tensor(0.0, device=modal_embeddings[0].device)
        batch_size = modal_embeddings[0].shape[0]
        num_modals = len(modal_embeddings)
        all_embeds = torch.cat(modal_embeddings, dim=0)
        all_embeds = F.normalize(all_embeds, dim=1)
        sim_matrix = torch.matmul(all_embeds, all_embeds.T) / temperature
        mask = torch.zeros_like(sim_matrix)
        for i in range(batch_size):
            start = i * num_modals
            end = (i + 1) * num_modals
            mask[start:end, start:end] = 1
        mask.fill_diagonal_(0)
        exp_sim = torch.exp(sim_matrix)
        pos_sum = (exp_sim * mask).sum(dim=1)
        neg_sum = (exp_sim * (1 - mask)).sum(dim=1)
        loss = -torch.log(pos_sum / (pos_sum + neg_sum + 1e-8)).mean()
        return loss


class TransformedDownStreamPredictor(nn.Module):
    def __init__(self, modal_num, modal_dim, latent_dim, encoder_hidden_dim, decoder_hidden_dim,
                 pretrain_model_path, task, omics_data_type, fixed, omics, kl_loss_weight,
                 use_moe=False, num_experts=3, expert_hidden_dim=128,
                 use_pathway_prior=False, pathway_gene_map=None,
                 pathway_relation_file=None, pathway_ids=None, pathway_attention_bias=None,
                 use_conditional_vae=False):
        super(TransformedDownStreamPredictor, self).__init__()
        self.k = modal_num
        self.cross_encoders = TransformedNet(
            modal_num, modal_dim, latent_dim, encoder_hidden_dim, decoder_hidden_dim,
            omics_data_type, kl_loss_weight,
            use_moe=use_moe, num_experts=num_experts, expert_hidden_dim=expert_hidden_dim,
            use_pathway_prior=use_pathway_prior, pathway_gene_map=pathway_gene_map,
            pathway_attention_bias=pathway_attention_bias, use_conditional_vae=use_conditional_vae
        )
        if pretrain_model_path:
            print('load pretrain model')
            model_pretrain_dict = torch.load(pretrain_model_path, map_location='cpu')
            self.cross_encoders.load_state_dict(model_pretrain_dict, strict=False)
        self.downstream_predictor = nn.Sequential(
            nn.Linear(latent_dim * self.k, 128),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(64, task['output_dim']),
            nn.Sigmoid()
        )
        omics_values = set(omics.values())
        for i in range(self.k):
            if i not in omics_values:
                print('fix cross-modal encoders')
                dfs_freeze(self.cross_encoders.encoders[:][i])
        if fixed:
            dfs_freeze(self.cross_encoders)

    def un_dfs_freeze_encoder(self):
        un_dfs_freeze(self.cross_encoders)

    def get_embedding(self, input_x, batch_size, omics, raw_expression=None, return_modalities=False):
        output, share_representation = self.cross_encoders(input_x, omics)
        embedding_tensor = []
        keys = list(omics.keys())
        share_features = [share_representation[omics[key]] for key in keys]
        share_features = sum(share_features) / len(keys)
        for i in range(self.k):
            mu_set = []
            log_var_set = []
            for j in range(len(omics)):
                latent_z, mu, log_var = output[omics[keys[j]]][i]
                mu_set.append(mu)
                log_var_set.append(log_var)
            poe_mu, poe_log_var = product_of_experts(mu_set, log_var_set)
            poe_latent_z = reparameterize(poe_mu, poe_log_var)
            embedding_tensor.append(poe_mu)
        embedding_tensor = torch.cat(embedding_tensor, dim=1)
        return embedding_tensor

    def forward(self, input_x, batch_size, omics):
        multi_representation = self.cross_encoders.get_embedding(input_x, batch_size, omics)
        downstream_output = self.downstream_predictor(multi_representation)
        return downstream_output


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
        self.encoderA = nn.Sequential(
            nn.Linear(input_dims_a, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], latent_dim)
        )
        self.decoderA = nn.Sequential(
            nn.Linear(latent_dim, hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], input_dims_a)
        )
        self.encoderB = nn.Sequential(
            nn.Linear(input_dims_b, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], latent_dim)
        )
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
        z_a = self.encoderA(x_a)
        z_b = self.encoderB(x_b)
        recon_a_from_a = self.decoderA(z_a)
        recon_b_from_a = self.decoderB(z_a)
        recon_a_from_b = self.decoderA(z_b)
        recon_b_from_b = self.decoderB(z_b)
        recon_a_loss = reconstruction_loss(x_a, recon_a_from_a, 1, 'gaussian') + reconstruction_loss(x_a, recon_a_from_b, 1, 'gaussian')
        recon_b_loss = reconstruction_loss(x_b, recon_b_from_b, 1, 'gaussian') + reconstruction_loss(x_b, recon_b_from_a, 1, 'gaussian')
        return recon_a_from_a, recon_b_from_a, recon_a_from_b, recon_b_from_b, recon_a_loss, recon_b_loss