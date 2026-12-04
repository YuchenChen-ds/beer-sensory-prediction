# 啤酒感官预测与约束风格生成

**Beer Sensory Prediction and Constrained Style Generation**

从 231 项化学/理化特征预测 50 维感官评分，识别关键关联化合物，并生成满足硬约束的目标风格配方。
*Predicting 50 continuous sensory attributes from 231 chemical features, identifying key associated compounds, and generating target-style formulations under hard constraints.*

> 2026 年第七届 MathorCup 数学应用挑战赛 · 大数据挑战赛复赛作品（初赛晋级复赛，队伍编号 MCB2605150）

---

## 概览 Overview

| 项目 | 说明 |
|---|---|
| 任务类型 | 多输出回归 + 关联因素挖掘 + 条件生成 / 约束优化 |
| 数据规模 | 250 款啤酒 × 231 项化学与理化特征 × 50 项连续感官标签 |
| 核心技术 | ExtraTrees 多输出回归、分布匹配分级读出、Pearson Top-3 + Louvain 社群、收缩高斯生成、多起点约束搜索 |
| 语言/依赖 | Python 3，pandas / NumPy / scikit-learn / SciPy / NetworkX |
| 评价方式 | 5 折交叉验证 + 折外预测、Bootstrap 重采样、缺失压力测试 |

![技术路线](figures/fig_01_roadmap.svg)

## 三个问题 Three Problems

### 问题一 · 缺失稳健的多输出感官评分

在真实缺失条件下预测 50 维连续感官评分并输出 0–6 相对等级。采用**折内中位数填补 → 多输出 ExtraTrees 回归 → 内层折外预测校准分级切点**的嵌套结构，避免验证信息泄漏进分级切点。共比较 14 种模型/读出组合后确定该方案。

### 问题二 · 强共线背景下的关键关联因素

按 `|Pearson| ≥ 0.6` 构建 **231 节点、266 边**的共表达网络，用 Louvain 划分出 **120 个统计社群**；对每个感官维度筛选绝对相关性最高的 3 项因素，并用 **500 次 Bootstrap** 量化入选稳定性，区分"真实关联"与"相关因素间的替代效应"。

### 问题三 · 风格条件生成与约束迁移

对 22 种风格各生成 100 条化学谱（逐风格收缩高斯、方差校准、训练范围投影），并将 11 款 Pils/Lager 样本向 Tripel 风格迁移。迁移搜索同时施加 **5 项化学保护坐标不升**、**6 项预测缺陷等级不升**及近邻支持约束。

## 结果 Results

### 问题一（30 维香气与风味主任务，折外预测）

| 指标 | 数值 |
|---|---|
| 二次加权 Kappa (QWK) | **0.4294** |
| 连续值 MAE | **0.3483** |
| Spearman 相关系数 | 0.4272 |
| ±1 级准确率 | **55.37%** |
| 随机遮蔽 30% 特征后 MAE 增幅 | **+5.30%** |

### 问题二（关联因素与稳定性）

| 指标 | 数值 |
|---|---|
| 主验证 NMSE | 0.8783 |
| 因素平均入选频率（Bootstrap） | 0.5684 |
| 因素集合 / 社群集合 Jaccard | 0.4584 / 0.5693 |

社群层面重合度高于单因素层面，说明部分排名波动源于相关因素间的替代——这是本问的核心发现。

### 问题三（约束迁移，11 款样本）

| 指标 | 数值 |
|---|---|
| 目标近邻距离平均改善 | **19.08%** |
| 化学保护坐标上升数 | **0** |
| 预测缺陷等级上升数 | **0** |

![问题一预测与等级混淆](figures/fig_06_q1_pred_scatter.svg)

## 仓库结构 Structure

```
beer-sensory-prediction/
├── src/                     # 求解代码
│   ├── main.py              # 三问正式求解入口（支持新数据预测）
│   ├── problem1.py          # Q1 中位数填补 + 多输出 ExtraTrees + 内层 OOF 分布匹配
│   ├── problem2.py          # Q2 Pearson Top-3 + 官方相关图/Louvain + 500 次 Bootstrap
│   ├── problem3.py          # Q3 收缩高斯生成 + 多起点约束迁移
│   ├── comparison_q1.py     # Q1 的 14 种模型/读出组合对比
│   ├── comparison_q2.py     # Q2 的 8 种归因方案对比
│   ├── reproduce.py         # 一键串联求解、对比、绘图与核验
│   └── ...                  # 输入校验、导出、约束审计、合理性检查
├── data/                    # 示例数据（见下方数据说明）
├── figures/                 # 22 张图的生成脚本与 SVG 矢量图
└── requirements.txt
```

## 快速开始 Quick Start

```bash
pip install -r requirements.txt

# 完整复现：正式求解 → 方法对比 → 核验
python src/reproduce.py --stage final --overwrite
python src/reproduce.py --stage compare
python src/reproduce.py --stage check

# 只跑三问最终模型
python src/main.py --output-dir ./results

# 对新数据做 Q1 推理（CSV 需含 beer_id 与 231 个特征列，可无标签）
python src/main.py --mode predict --input ./new_data.csv --output-dir ./new_results
```

主要输出：`results/q1` 评分表、`results/q2/*_top3_key_compounds.csv`、`results/q3/final` 生成谱与迁移结果。

## 数据说明 Data Notes

- `data/1.csv`、`data/2.csv`、`data/4.csv`、`data/feature_mapping.csv` 为赛题提供的公开数据片段，随仓库提供以便复现。
- **`8.xlsx`（校准化学数据集/感官阈值/感官名称三个工作表）未纳入仓库**：该文件为赛事官方多工作表数据表，受赛事数据使用约定约束，请从赛事官方渠道获取并放置于 `data/8.xlsx`。
- 因赛事约定，本仓库不包含参赛论文全文与承诺书等材料。

## 复现边界 Reproduction Boundary

现有数据已被反复研究，仓库内的交叉验证与留出划分**不等同于**赛事评委的隐藏测试集，重跑不构成新的独立验证。缺失压力测试与 Bootstrap 重采样用于刻画稳定性，而非提升分数。

## 作者 Author

陈雨辰（Yuchen Chen）· 中国石油大学（华东）理学院 · 数据科学与大数据技术
队伍成员：陈雨辰、刘航睿 等（三人队）

> 代码与结论为团队参赛作品；本仓库为整理后的展示版本，目录结构已英文化，数据路径同步调整为 `data/`。
