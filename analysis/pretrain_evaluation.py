# analysis/pretrain_evaluation.py
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

# 1. 加载预训练嵌入
embeddings = torch.load('../result/model/embeddings/train_pancancer_embedding_fold0_epoch0.pt')
labels = torch.load('../result/model/embeddings/train_labels_fold0_epoch0.pt')
embeddings = embeddings.cpu().detach()
labels = labels.cpu().detach()
emb_np = embeddings.numpy()
labels_np = labels.numpy()
# 2. t-SNE可视化
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
emb_2d = tsne.fit_transform(embeddings.numpy())

plt.figure(figsize=(12, 10))
scatter = plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels.numpy(), cmap='tab20', alpha=0.6)
plt.colorbar(scatter)
plt.title('t-SNE visualization of pre-trained embeddings')
plt.savefig('../result/figures/tsne_pretrain.png', dpi=300, bbox_inches='tight')

# 3. 量化指标
silhouette = silhouette_score(embeddings.numpy(), labels.numpy())
print(f"Silhouette Score: {silhouette:.4f}")

# 4. 按癌种计算聚类纯度
from sklearn.metrics import confusion_matrix
def cluster_purity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    return np.sum(np.max(cm, axis=0)) / np.sum(cm)

kmeans = KMeans(n_clusters=len(np.unique(labels)), random_state=42, n_init=10)
pred_labels = kmeans.fit_predict(embeddings.numpy())
purity = cluster_purity(labels.numpy(), pred_labels)
print(f"Cluster Purity: {purity:.4f}")