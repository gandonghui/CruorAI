# 凝血异常预测系统 — 产品需求文档 (PRD)

**Product Requirements Document**
**版本**: v1.0 · **日期**: 2026-02-27 · **状态**: 已实现（研究原型）

---

## 1. 产品概述

### 1.1 产品定位

基于 MIMIC-IV / eICU-CRD 重症数据库的 **多场景凝血功能障碍机器学习预测系统**。面向重症医学科(ICU)临床医生与研究人员，提供从原始病历数据到临床决策支撑的端到端解决方案，目标提前 **6–24 小时** 预警凝血异常事件。

### 1.2 技术架构约束

| 层级 | 选型 | 说明 |
|------|------|------|
| 前端 | **Streamlit** | 交互式仪表盘 |
| 存储 | **SQLite3** | 每个疾病场景独立 `.db` 文件 |
| ML Pipeline | Python 脚本 | `pipeline.py` 链式编排 |
| 业务隔离层 | `predict_business_logic.py` | 推断/SHAP 计算与 UI 解耦 |

### 1.3 目标用户

| 用户角色 | 核心需求 |
|---------|---------|
| ICU 临床医生 | 提前获取凝血异常预警，理解驱动因素 |
| 临床研究员 | 快速训练、评估多场景模型，撰写论文 |
| 数据工程师 | 可复现的 ETL 管线与数据质量报告 |

---

## 2. 覆盖临床场景

系统支持 **6 大凝血障碍场景**，每场景拥有独立的队列筛选、标签逻辑与检验指标集：

| 场景 | 全称 | ICD-10 | 预测时窗 | 预期样本量 | 预期 AUROC |
|------|------|--------|---------|-----------|-----------|
| **DIC** | 弥散性血管内凝血 | D65 | 12–24h | 数千例 | 0.85–0.92 |
| **PPH** | 产后出血 | O72.x | 产程–产后2h | ~126例 | 0.78–0.85 |
| **HELLP** | HELLP综合征 | O14.2 | 6–24h | ~30例 | 列线图 |
| **VTE** | 静脉血栓栓塞 | I26/I80/I82 | 每日评估 | ~4454例 | 0.80–0.88 |

---

## 3. 功能需求

### 3.1 数据工程模块

#### FR-3.1.1 数据提取与队列构建

- 从 SQLite 数据库（源自 eICU/MIMIC CSV）加载患者队列
- 支持按疾病定义（`DISEASE_CRITERIA`）进行性别、年龄、ICD 关键词筛选
- 支持自定义检验指标列表（`DIC_LABS`, `HELLP_LABS`, `VTE_LABS`, `PPH_LABS`）

**相关代码**: `pipeline.py:step1_load_cohort`, `pipeline.py:step2_extract_lab_data`, `config.py:DISEASE_CRITERIA`

#### FR-3.1.2 数据预处理

| 子功能 | 描述 | 实现位置 |
|--------|------|---------|
| 生理极值过滤 | 基于 `PHYSIOLOGICAL_RANGES` 字典裁剪异常值 | `data_preprocessing.py:filter_outliers` |
| 单位标准化 | 自动转换 g/L↔g/dL、/uL↔x1000 等 | `data_preprocessing.py:standardize_units` |
| Z-Score 标准化 | 按检验项目分组归一化 | `data_preprocessing.py:standardize_values` |
| 时间网格对齐 | 将不规则时间序列对齐到固定间隔（默认 1h） | `data_preprocessing.py:resample_to_grid` |
| 线性/PCHIP 插值 | 短缺口插值，超过 `max_gap_hours` 不插值 | `data_preprocessing.py:interpolate_missing` |
| LOCF 前向填充 | 支持带时间衰减的 Last Observation Carried Forward | `data_preprocessing.py:apply_locf` |
| 分层缺失处理 | 按缺失率分三档（>70%/20–70%/<20%）策略处理 | `data_preprocessing.py:handle_missing_values` |
| 高级插补 (MissForest) | 基于 `miceforest` 迭代随机森林填补宽表 | `advanced_imputation.py:impute_missforest` |
| 高斯过程插补 | 对连续时序特征进行 GP 回归插值 | `advanced_imputation.py:impute_gaussian_process` |
| 数据质量报告 (DQR) | 插值前后分布偏移检验 | `data_quality.py:DataQualityReporter` |

#### FR-3.1.3 缺失指示符

- 对 D-dimer 等 MNAR（非随机缺失）高缺失指标，自动创建 `xxx_is_missing` 二值特征
- 全局缺失指示符矩阵 `missingness_indicators`

---

### 3.2 特征工程模块

#### FR-3.2.1 统计特征

在 6h / 12h / 24h 三个滑动窗口内计算 Min / Max / Mean / Median / Std / CV / Last 共 7 类统计量。

**实现**: `feature_engineering.py:compute_statistical_features`

#### FR-3.2.2 动态特征

- 速度（一阶导数）：血小板下降速率为最强预测因子
- 加速度（二阶导数）
- 相对变化率

**实现**: `feature_engineering.py:compute_dynamic_features`

#### FR-3.2.3 领域知识特征

| 特征 | 公式/逻辑 |
|------|----------|
| SOFA 凝血评分 | 基于血小板分档 (0–4) |
| 休克指数 (SI) | HR / SBP |
| 中性粒/淋巴比 (NLR) | Neutrophils / Lymphocytes |
| 血小板/淋巴比 (PLR) | Platelets / Lymphocytes |

**实现**: `feature_engineering.py:compute_domain_knowledge_features`

#### FR-3.2.4 交互特征

- 凝血三联征：PLT × PT × Fibrinogen
- 肝功能 × 凝血功能 (AST/ALT × INR)

**实现**: `feature_engineering.py:compute_interaction_features`

#### FR-3.2.5 文本特征

- 对 `apacheadmissiondx` 使用 TF-IDF (max_features=50) 提取入院诊断文本特征

**实现**: `feature_engineering.py:process_text_features`

#### FR-3.2.6 人口统计学特征

- Gender (one-hot), Age, 入院身高/体重

**实现**: `feature_engineering.py:process_demographics`

#### FR-3.2.7 高级特征 (可选)

- **tsfresh** 全量时序特征提取
- **Boruta / RFE** 特征选择
- **VIF** 多重共线性分析

---

### 3.3 标签工程模块

#### FR-3.3.1 ISTH 评分标签

基于 PLT / PT / Fibrinogen / D-dimer 四维度计算 ISTH 显性 DIC 评分 (0–8)，映射为三级标签：

| 评分 | 标签 | 含义 |
|------|------|------|
| 0–2 | 0 | Normal |
| 3–4 | 1 | Pre-DIC |
| ≥5 | 2 | Overt DIC |

**实现**: `label_engineering.py:calculate_isth_score`, `generate_isth_labels`

#### FR-3.3.2 混合规则标签 (Hybrid Labeling)

为每个场景定义 ICD + Lab 联合规则：

| 场景 | Lab 规则 |
|------|---------|
| DIC | ISTH ≥ 5 (Overt) 或 ≥ 3 (Pre-DIC) |
| TIC | INR > 1.5 AND Fibrinogen < 150 mg/dL |
| HELLP | PLT < 100 AND LDH > 600 AND AST > 70 |
| PPH | Fibrinogen < 200 mg/dL |
| VTE | D-dimer > 0.5 mg/L |

**实现**: `label_engineering.py:generate_hybrid_labels`

#### FR-3.3.3 多预测时窗标签

生成 6h / 24h / 72h 多窗口动态标签：当前时刻是否在未来 H 小时内发生 Overt DIC。

**实现**: `label_engineering.py:generate_dynamic_horizons`

---

### 3.4 模型训练模块

#### FR-3.4.1 支持的模型类型

| 模型 | 类型键 | 适用场景 |
|------|--------|---------|
| XGBoost | `xgboost` | 大样本主模型 |
| LightGBM | `lightgbm` | 大样本主模型 |
| 逻辑回归 | `logistic_regression` | 基线/列线图 |
| 贝叶斯 LR | `bayesian_lr` | 产科小样本 (PPH/HELLP) |
| Stacking 集成 | `stacking` | XGB + LGBM + LR 三层堆叠 |
| STraTS | `strats` | 时序 Transformer（原始时序建模） |

**实现**: `model_training.py:CoagulationPredictor`

#### FR-3.4.2 类别不平衡处理

- SMOTE 过采样
- 随机欠采样
- SMOTE + 欠采样组合
- `class_weight='balanced'` 内置权重

**实现**: `model_training.py:handle_imbalance`

#### FR-3.4.3 超参数优化

基于 Optuna 的贝叶斯搜索，支持 XGBoost / LightGBM / LR / STraTS 的全参数空间搜索。

**实现**: `optimization.py:HyperparameterOptimizer`

#### FR-3.4.4 不确定性量化

- **Conformal Prediction**: 校准集计算非一致性阈值，生成统计保证的预测集合

**实现**: `model_training.py:calibrate_conformal`, `predict_conformal`

#### FR-3.4.5 特征对齐 (鲁棒性)

预测时自动对齐特征列到训练时记录的 `feature_names`，补齐缺失列、去除多余列，防止维度不匹配。

**实现**: `model_training.py:predict_proba`

---

### 3.5 模型评估模块

#### FR-3.5.1 核心评估指标

| 类别 | 指标 |
|------|------|
| 区分度 | AUROC, AUPRC (主指标) |
| 分类效果 | F1, Precision, Recall, Specificity |
| 校准度 | Brier Score, 校准曲线 |
| 增量价值 | NRI (净重分类改善), IDI (综合区分改善) |
| 时间价值 | Time-to-Event AUC (C-index), Clinical Time Gain |
| 公平性 | 亚组 (性别/年龄) FPR/FNR 差异 |

**实现**: `model_evaluation.py:ModelEvaluator`

#### FR-3.5.2 可视化输出

- ROC 曲线
- Precision-Recall 曲线
- 校准曲线 (Calibration Curve)
- 混淆矩阵热图
- SHAP Summary Plot + Bar Plot
- 单样本 SHAP Force Plot

---

### 3.6 交互式仪表盘 (Dashboard)

**入口**: `streamlit run dashboard.py`

#### 页面清单

| 页面 | 功能 | 实现文件 |
|------|------|---------|
| **Overview** | 数据集概览与基本统计 | `overview_page.py` |
| **Data Quality Review** | DQR 报告可视化 | `data_quality_view.py` |
| **Data Preprocessing** | 预处理步骤可视化与参数调整 | `data_preprocessing_page.py` |
| **Feature Engineering** | 特征矩阵浏览、VIF 分析、分布图 | `feature_engineering_page.py` |
| **Model Performance** | AUROC/AUPRC/混淆矩阵等评估结果 | `model_performance_page.py` |
| **Hyperparameter Optimization** | Optuna 调参过程可视化 | `optimization_page.py` |
| **Interpretability (SHAP)** | 全局/个体 SHAP 可解释性 | `model_explain_view.py` |
| **Patient View** | 单患者时序轨迹与风险曲线 | `patient_view.py` |
| **Pipeline Management** | 一键运行 ML 管线 | `pipeline_page.py` |

---

### 3.7 自动化管线

#### FR-3.7.1 单场景管线

8 步全流程：队列加载 → 数据提取 → 预处理 → 特征工程 → 标签生成 → 超参优化 → 模型训练 → 模型评估

**实现**: `pipeline.py:CoagulationPredictionPipeline.run_pipeline`

#### FR-3.7.2 多场景批量管线

按疾病定义自动拆分数据、独立建库、批量训练多个场景模型。

**实现**: `run_split_pipeline.py`

---

## 4. 非功能需求

| 需求 | 描述 |
|------|------|
| **可复现性** | Pipeline 产物全量持久化至 SQLite；`RANDOM_SEED=42` 固定 |
| **解耦性** | 业务逻辑 (`predict_business_logic.py`) 与 UI (`dashboard_components/`) 严格分离 |
| **鲁棒性** | 全部外部依赖 wrapped in `try/except`，降级不崩溃 |
| **可配置性** | 所有阈值、窗口、模型参数统一收口于 `config.py` |
| **可扩展性** | 新场景仅需在 `config.py` 添加 `DISEASE_CRITERIA` 条目 |

---

## 5. 数据流架构

```mermaid
graph LR
    A["原始 CSV/DB<br/>(MIMIC-IV / eICU)"] --> B["Step 1<br/>队列筛选"]
    B --> C["Step 2<br/>Lab 数据提取"]
    C --> D["Step 3<br/>数据预处理<br/>(滤值/插值/标准化)"]
    D --> E["Step 4<br/>特征工程<br/>(统计/动态/领域/交互)"]
    E --> F["Step 5<br/>标签工程<br/>(Hybrid Labeling)"]
    F --> G["Step 5.5<br/>Optuna 调参"]
    G --> H["Step 6<br/>模型训练"]
    H --> I["Step 7<br/>模型评估"]
    I --> J["Step 8<br/>SHAP 解释"]

    H --> K[("SQLite DB<br/>(模型/特征/评估)")]
    K --> L["Streamlit<br/>Dashboard"]
```

---

## 6. 目录结构

```text
凝血AI/
├── dashboard.py                  # Streamlit 入口
├── dashboard_components/         # UI 组件库 (DRY)
│   ├── overview_page.py
│   ├── data_preprocessing_page.py
│   ├── feature_engineering_page.py
│   ├── model_performance_page.py
│   ├── model_explain_view.py
│   ├── patient_view.py
│   ├── pipeline_page.py
│   ├── optimization_page.py
│   ├── data_quality_view.py
│   ├── sidebar.py
│   └── utils.py
├── config.py                     # 全局参数与阈值
├── data_preprocessing.py         # 数据清洗与插值
├── advanced_imputation.py        # MissForest / GP 高级插补
├── data_quality.py               # 数据质量报告
├── feature_engineering.py        # 特征工程
├── label_engineering.py          # 标签工程
├── model_training.py             # 模型训练 (XGB/LGBM/BLR/STraTS/Stacking)
├── model_evaluation.py           # 模型评估 (AUROC/NRI/C-index/SHAP)
├── optimization.py               # Optuna 超参优化
├── pipeline.py                   # 8 步管线控制器
├── run_split_pipeline.py         # 多场景批量运行器
├── predict_business_logic.py     # 推断业务逻辑隔离层
├── strats_model.py               # STraTS Transformer 模型定义
├── db_utils.py                   # SQLite 持久化工具
├── utils.py                      # 通用工具函数
├── create_data_split.py          # 数据拆分清单生成
├── docs/                         # 文档
│   ├── Readme.md
│   ├── 凝血异常预测系统.md
│   └── PRD.md (本文件)
└── requirements.txt              # 依赖清单
```

---

## 7. 依赖技术栈

| 类别 | 包 | 用途 |
|------|---|------|
| 核心 | pandas, numpy, scipy | 数据处理与数值计算 |
| ML | scikit-learn, xgboost, lightgbm | 模型训练 |
| 深度学习 | torch | STraTS Transformer |
| 插补 | miceforest | MissForest 迭代填补 |
| 生存分析 | lifelines | C-index 计算 |
| 特征 | tsfresh, Boruta, statsmodels | 时序特征/选择/VIF |
| 调参 | optuna | 贝叶斯超参搜索 |
| 不平衡 | imbalanced-learn | SMOTE / 欠采样 |
| 可视化 | matplotlib, seaborn, plotly | 静态/交互式图表 |
| 可解释 | shap | SHAP 特征解释 |
| 前端 | streamlit | 仪表盘 |
| 存储 | sqlite3 (内置) | 持久化 |

---

## 8. 风险与已知限制

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| D-dimer 缺失率 60–80% (MNAR) | DIC 核心指标数据不完整 | 缺失指示符 + MissForest + 代理指标 |
| HELLP 样本仅 ~30 例 | 模型不可信 | 降级为贝叶斯 LR / 列线图 |
| TF-IDF 特征导致 train/test 列不一致 | LightGBM Fatal 错误 | `predict_proba` 中已实现特征对齐 |
| 标签模糊（ICD 编码不准确） | 学到噪声模式 | Hybrid Labeling + 专家审核 |
| 外部验证分布偏移 (MIMIC→eICU) | AUC 衰减 | PSI 监控 + 特征鲁棒性审查 |

---

## 9. 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-02-27 | 基于系统代码与文档生成初版 PRD |
