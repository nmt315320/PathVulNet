# analysis/survival_evaluation.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# 1. 加载生存结果
cindex_df = pd.read_csv('../result/survival_cindex.csv')
print(cindex_df.groupby('cancer')['multiomics'].mean())

# 2. 对每个癌种绘制KM曲线
for cancer in ['BRCA', 'LUAD', 'COAD', 'HNSC']:
    df = pd.read_csv(f'../result/survival_predictions_{cancer}_fold0.csv')

    # 按风险分数中位数分组
    median_risk = df['risk_score'].median()
    df['risk_group'] = df['risk_score'].apply(lambda x: 'High' if x > median_risk else 'Low')

    # KM曲线
    kmf = KaplanMeierFitter()
    fig, ax = plt.subplots(figsize=(8, 6))
    for group in ['Low', 'High']:
        mask = df['risk_group'] == group
        kmf.fit(df[mask]['time'], df[mask]['event'], label=f'{group} Risk (n={mask.sum()})')
        kmf.plot_survival_function(ax=ax)

    ax.set_title(f'Kaplan-Meier: {cancer}')
    ax.set_xlabel('Time (months)')
    ax.set_ylabel('Survival Probability')

    # Log-rank检验
    from lifelines.statistics import logrank_test

    result = logrank_test(
        df[df['risk_group'] == 'Low']['time'],
        df[df['risk_group'] == 'High']['time'],
        df[df['risk_group'] == 'Low']['event'],
        df[df['risk_group'] == 'High']['event']
    )
    ax.text(0.7, 0.9, f'p={result.p_value:.4f}', transform=ax.transAxes)

    plt.savefig(f'../result/figures/km_curve_{cancer}.png', dpi=300, bbox_inches='tight')
    plt.close()