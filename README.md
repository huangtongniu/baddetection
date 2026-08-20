# Semiconductor Defect Detection Project (baddetection)

半导体工业坏点与芯片表面缺陷检测系统。

## 项目概述 (Project Overview)
本项目针对工业半导体芯片表面微观缺陷（34类缺陷，长尾/小样本分布），基于 YOLO11 与两阶段检测分类框架进行研究与落地。

- **Stage 1 (芯片定位器 Locator)**: 定位并自适应裁切 4 颗独立芯片本体 (`component`)。
- **Stage 2 (缺陷分类器 Classifier)**: 基于单颗高分辨率切片进行 34 类细粒度缺陷判别 (YOLO11s-cls / DINOv2)。

## 目录结构 (Directory Structure)
- `ultralytics/` : 核心算法与 YOLO11 源码框架
  - `ultralytics/as.py` : 5折交叉验证分类训练与评估脚本
  - `ultralytics/datah.ipynb` : 数据预处理与分层划分
  - `ultralytics/坏品检测.md` : 实验记录与技术思路方案
  - `ultralytics/cfg/datasets/` : 数据集配置文件 (bad1.yaml, NEU-DET.yaml)
- `30粒坏品图片/` : 原始半导体样本大图 (由 .gitignore 忽略以保持仓库轻量)
- `NEU-DET/` : 表面缺陷基准数据集

## 快速上手 (Quick Start)
1. 安装依赖：
   ```bash
   pip install -e ultralytics
   pip install scikit-learn pandas numpy
   ```
2. 运行分类交叉验证训练：
   ```bash
   cd ultralytics/ultralytics
   python as.py
   ```
