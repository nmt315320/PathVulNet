import os
import sys
import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.Transformed_model import TransformedNet
from model.DependencyPredictor import DependencyPredictor
from dataset.depmap_dataset import DepMapDataset
from model.pathway_utils import load_pathway_gene_map, get_pathway_attention_bias

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # -------------------- 1. 加载TCGA特征列表（用于对齐）--------------------
    print("Loading TCGA feature lists...")
    tcga_genes = pd.read_csv(args.gene_names_file)['gene_symbol'].tolist()
    with open(args.meth_features_file, 'r') as f:
        tcga_meth = [line.strip() for line in f]
    with open(args.mut_genes_file, 'r') as f:
        tcga_mut = [line.strip() for line in f]
    with open(args.cnv_features_file, 'r') as f:
        tcga_cnv = [line.strip() for line in f]

    # -------------------- 2. 加载DepMap数据集（强制对齐）--------------------
    print("Loading DepMap dataset with alignment...")
    dataset = DepMapDataset(
        omics_dir=args.depmap_omics_dir,
        dependency_file=args.dependency_file,
        gene_fingerprints_npy=args.gene_fingerprint_npy,
        tcga_gene_list=tcga_genes,
        tcga_meth_list=tcga_meth,
        tcga_mut_list=tcga_mut,
        tcga_cnv_list=tcga_cnv
    )

    # 自动获取特征维度
    modal_dim = [
        dataset.expr_arr.shape[1],
        dataset.meth_arr.shape[1],
        dataset.mut_arr.shape[1],
        dataset.cnv_arr.shape[1]
    ]
    print(f"Auto-detected modal dimensions: {modal_dim}")

    # 获取指纹维度
    print("Loading gene fingerprint matrix...")
    gene_fingerprints_np = np.load(
    args.gene_fingerprint_npy).astype(np.float32)
    if gene_fingerprints_np.ndim != 2:
        raise ValueError(        f"Gene fingerprint matrix must be 2D, "        f"got shape {gene_fingerprints_np.shape}"    )
    fingerprint_dim = gene_fingerprints_np.shape[1]
    print(    f"Gene fingerprint matrix shape: "    f"{gene_fingerprints_np.shape}")
    print(f"Fingerprint dimension: {fingerprint_dim}")
    # fingerprint 基本质量控制
    zero_rows = np.all(    gene_fingerprints_np == 0,    axis=1)
    unique_fp = np.unique(    gene_fingerprints_np,    axis=0).shape[0]
    nnz = (    gene_fingerprints_np != 0).sum(axis=1)
    print(
    f"Zero fingerprint rows: "
    f"{zero_rows.sum()} / {len(zero_rows)} "
    f"({zero_rows.mean():.2%})")
    print(
    f"Unique fingerprints: "
    f"{unique_fp} / {len(gene_fingerprints_np)} "
    f"({unique_fp / len(gene_fingerprints_np):.2%})")
    print(
    f"Median nonzero features per gene: "
    f"{np.median(nnz):.1f}")
    _, _, sample_fp = dataset[0]
    if sample_fp.shape[0] != fingerprint_dim:
        raise RuntimeError(
        f"Dataset fingerprint dimension "
        f"{sample_fp.shape[0]} does not match "
        f"loaded fingerprint dimension {fingerprint_dim}"    )
    gene_fingerprints_tensor = torch.from_numpy(    gene_fingerprints_np)




    # -------------------- 3. 模型配置（从预训练模型加载）--------------------
    omics_data_type = ['gaussian', 'gaussian', 'gaussian', 'gaussian']
    pathway_gene_map = None
    pathway_attention_bias = None
    if args.use_pathway_prior:
        print("Loading pathway prior...")
        gene_names = tcga_genes
        pathway_gene_map = load_pathway_gene_map(        args.pathway_gmt,        gene_names    )
        pathway_ids = list(        pathway_gene_map.keys()    )
        pathway_attention_bias = get_pathway_attention_bias(
        args.pathway_relation_file,
        pathway_ids,
        species_prefix='R-HSA'    )
        print(
        f"Loaded {len(pathway_gene_map)} pathways."    )
    else:
        print(
        "Pathway prior disabled for dependency-head training."    )
    
    
    
    
    

    print("Building feature extractor from pretrained model...")
    pretrained_net = TransformedNet(
        modal_num=4,
        modal_dim=modal_dim,
        latent_dim=args.latent_dim,
        encoder_hidden_dims=args.encoder_hidden_dims,
        decoder_hidden_dims=args.decoder_hidden_dims,
        omics_data_type=omics_data_type,
        kl_loss_weight=args.kl_loss_weight,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        transformer_dim=args.transformer_dim,
        use_moe=args.use_moe,
        num_experts=args.num_experts,
        expert_hidden_dim=args.expert_hidden_dim,
        use_pathway_prior=args.use_pathway_prior,
        pathway_gene_map=pathway_gene_map,
        pathway_attention_bias=pathway_attention_bias
    )
    pretrained_net.load_state_dict(torch.load(args.pretrain_model_path, map_location='cpu'))
    pretrained_net = pretrained_net.to(device)
    for param in pretrained_net.parameters():
        param.requires_grad = False
    pretrained_net.eval()
    print("Feature extractor loaded and frozen.")

    # 计算样本嵌入维度（与 DependencyPredictor 所需一致）
    with torch.no_grad():
        dummy_input = [torch.zeros(1, d).to(device) for d in modal_dim]
        dummy_raw = dummy_input[0]
        emb = pretrained_net.get_embedding(dummy_input, 1, {'gex':0, 'methy':1, 'mut':2, 'cna':3}, raw_expression=dummy_raw)
        emb_dim = emb.shape[-1]
    print(f"Sample embedding dimension: {emb_dim}")

    # -------------------- 4. 划分训练/验证集 --------------------
    train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=args.val_ratio, random_state=42)
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    print(f"Train pairs: {len(train_dataset)}, Val pairs: {len(val_dataset)}")

    # -------------------- 5. 构建 DependencyPredictor --------------------
    model = DependencyPredictor(
    feature_extractor=pretrained_net,
    gene_fingerprints=gene_fingerprints_tensor,
    emb_dim=emb_dim,
    hidden_dims=args.regressor_hidden_dims,
    dropout=args.dropout).to(device)
    print(    "Dependency predictor created:")
    print(    f"  embedding dimension   = {model.emb_dim}")
    print(    f"  fingerprint dimension = {model.fingerprint_dim}")
    print(    f"  regressor input dim   = "    f"{model.regressor[0].in_features}")
    expected_input_dim = (    emb_dim + fingerprint_dim)
    if model.regressor[0].in_features != expected_input_dim:
        raise RuntimeError(
        f"Regressor input dimension mismatch: "
        f"{model.regressor[0].in_features} "
        f"vs expected {expected_input_dim}"
    )
    
    
    

    # 只训练回归头
    optimizer = torch.optim.Adam(model.regressor.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=args.scheduler_patience)
    criterion = nn.MSELoss()

    # -------------------- 6. 训练循环 --------------------
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for omics_dict, labels, fingerprints in loop:
            input_x = [omics_dict['gex'].to(device), omics_dict['methy'].to(device),
                       omics_dict['mut'].to(device), omics_dict['cna'].to(device)]
            raw_expr = omics_dict['gex'].to(device)
            labels = labels.to(device)
            fingerprints = fingerprints.to(device)

            optimizer.zero_grad()
            pred = model(input_x, len(input_x[0]), raw_expression=raw_expr, fingerprints=fingerprints)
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
                input_x = [omics_dict['gex'].to(device), omics_dict['methy'].to(device),
                           omics_dict['mut'].to(device), omics_dict['cna'].to(device)]
                raw_expr = omics_dict['gex'].to(device)
                labels = labels.to(device)
                fingerprints = fingerprints.to(device)
                pred = model(input_x, len(input_x[0]), raw_expression=raw_expr, fingerprints=fingerprints)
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
            torch.save(model.state_dict(), args.dependency_head_path)
            # 同时保存模型配置，供后续扫描使用
            config = {
    'emb_dim': emb_dim,
    'fingerprint_dim': fingerprint_dim,
    'regressor_hidden_dims': args.regressor_hidden_dims,
    'dropout': args.dropout,

    'modal_dim': modal_dim,
    'latent_dim': args.latent_dim,
    'encoder_hidden_dims': args.encoder_hidden_dims,
    'decoder_hidden_dims': args.decoder_hidden_dims,
    'transformer_layers': args.transformer_layers,
    'transformer_heads': args.transformer_heads,
    'transformer_dim': args.transformer_dim,
    'use_moe': args.use_moe,
    'num_experts': args.num_experts,
    'expert_hidden_dim': args.expert_hidden_dim,
    'use_pathway_prior': args.use_pathway_prior,
    'kl_loss_weight': args.kl_loss_weight,

    # 新增：明确记录 fingerprint 来源
    'gene_fingerprint_npy':
        os.path.abspath(args.gene_fingerprint_npy),

    'fingerprint_num_genes':
        int(gene_fingerprints_np.shape[0]),

    'fingerprint_zero_rows':
        int(zero_rows.sum()),

    'fingerprint_zero_fraction':
        float(zero_rows.mean()),

    'fingerprint_unique_rows':
        int(unique_fp),

    'pretrain_model_path':
        os.path.abspath(args.pretrain_model_path),

    'dependency_head_version':
        '3115_deepdep_official'
}
            with open(args.dependency_head_path.replace('.pt', '_config.json'), 'w') as f:
                json.dump(config, f, indent=2)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print("Early stopping triggered.")
                break

    print(f"Training finished. Best validation loss: {best_val_loss:.4f}. Model saved to {args.dependency_head_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 数据路径
    parser.add_argument("--gene_names_file", default="../TCGA_PanCancer_Dataset/gene_names.csv")
    parser.add_argument("--meth_features_file", default="../TCGA_PanCancer_Dataset/tcga_meth_features.txt")
    parser.add_argument("--mut_genes_file", default="../TCGA_PanCancer_Dataset/tcga_mut_genes.txt")
    parser.add_argument("--cnv_features_file", default="../TCGA_PanCancer_Dataset/tcga_cnv_features.txt")
    parser.add_argument("--depmap_omics_dir", default="../dataset/omics/")
    parser.add_argument("--dependency_file", default="../dataset/dependency.csv")
    parser.add_argument(
    "--gene_fingerprint_npy",    default="../TCGA_PanCancer_Dataset/"            "cgp_fingerprint_deepdep_official_6016x3115.npy")
    parser.add_argument("--pathway_gmt", default="../TCGA_PanCancer_Dataset/Reactome_2024.gmt")
    parser.add_argument("--pathway_relation_file", default="../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt")
    parser.add_argument("--pretrain_model_path", default="../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt")
    parser.add_argument(    "--dependency_head_path",    default="../result/dependency_head_3115.pt")
    # 模型超参
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--encoder_hidden_dims", nargs="+", type=int, default=[2048, 512])
    parser.add_argument("--decoder_hidden_dims", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--transformer_layers", type=int, default=2)
    parser.add_argument("--transformer_heads", type=int, default=8)
    parser.add_argument("--transformer_dim", type=int, default=512)
    parser.add_argument("--use_moe", action="store_true", default=True)
    parser.add_argument("--num_experts", type=int, default=3)
    parser.add_argument("--expert_hidden_dim", type=int, default=128)
    parser.add_argument("--use_pathway_prior", action="store_true", default=False)
    parser.add_argument("--kl_loss_weight", type=float, default=0.01)
    parser.add_argument("--regressor_hidden_dims", nargs="+", type=int, default=[256, 128])
    parser.add_argument("--dropout", type=float, default=0.2)
    # 训练超参
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--scheduler_patience", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    main(args)