#!/bin/bash
# 运行所有分析（按顺序）
cd "$(dirname "$0")/.." || exit

echo "Step 1: 合成致死网络..."
python -m analysis.se_network

echo "Step 2: 虚拟CRISPR筛选..."
python -m analysis.virtual_crispr

echo "Step 3: 通路归因分析..."
python -m analysis.pathway_analysis

echo "Step 4: DepMap验证..."
python -m analysis.validation

echo "所有分析完成！结果保存在 result/ 目录下。"