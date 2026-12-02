# analysis/classification_evaluation.py
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 加载分类结果
df = pd.read_csv('../result/classification_metrics.csv')
print(df.groupby('fold')[['acc', 'precision', 'recall', 'f1']].mean())

# 2. 按癌种分析（如果有每个样本的预测结果）
# 加载测试集预测
pred_df = pd.read_csv('../result/classification_predictions_fold0.csv')
print(classification_report(pred_df['true_label'], pred_df['pred_label']))

# 3. 混淆矩阵（识别易混淆的癌种对）
cm = confusion_matrix(pred_df['true_label'], pred_df['pred_label'])
plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig('../result/figures/confusion_matrix.png', dpi=300, bbox_inches='tight')

# 4. 按癌种F1分数排序
f1_by_cancer = pd.DataFrame({
    'cancer': range(len(np.unique(pred_df['true_label']))),
    'f1': [f1_score(pred_df['true_label'] == i, pred_df['pred_label'] == i) 
           for i in range(len(np.unique(pred_df['true_label'])))]
}).sort_values('f1', ascending=False)
print(f1_by_cancer)