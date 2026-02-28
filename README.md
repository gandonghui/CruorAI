# 凝血异常预测模型 (Coagulopathy Prediction System)

基于 MIMIC-IV / eICU 数据库的重症凝血功能障碍机器学习预测系统。本项目结合临床领域知识与数据驱动算法，构建了从数据清洗、特征工程到临床决策评估的全流程解决方案。

**⚠️ 架构声明：本系统的核心交互端与存储严格限定于 Streamlit + SQLite3 架构。**

## 核心亮点 (Key Features)

- ✅ **科学的数据清洗与高级插补**: 引入 `miceforest` 进行基于随机森林的宽表多重插补，并为 D-dimer 等 MNAR（非随机缺失）特征设计了独立缺失指示符，提升模型对异常缺漏的感知能力。
- ✅ **特征工程升维**: 融入多种领域知识特征，包括 AST/ALT肝肾交互系数，以及动态引入红细胞体积分布宽度 (RDW)、破碎红细胞 (Schistocytes) 及降钙素原 (PCT) 等权威检验指标。
- ✅ **多维场景混合标签 (Hybrid Labs)**: 不再单一依赖 ISTH 评分。通过 ICD 编码与临床实验室基线（如纤维蛋白原、血小板等）的联合规则，支持对 DIC、TIC、PPH、HELLP、VTE 等 6 大凝血障碍场景的动态二分类标签构造。
- ✅ **针对小样本的动态学习框架**: 除 XGBoost、LightGBM 之外，针对产科（O&G）、VTE 等极端稀疏样本场景，集成并原生支持通过强 L2 正则化的 **贝叶斯逻辑回归 (Bayesian LR)**。
- ✅ **时间感知与临床价值评估 (Evaluation)**: 使用 `lifelines` 计算动态的 **Time-to-Event AUC (C-index)** 应对删失数据；新增 **Clinical Time Gain (提前预警时间)** 指标以客观量化模型拦截险情的时效性。

---

## 严苛的 MLOps 与解耦设计 (Decoupled Architecture)

- 数据库持久化：所有步骤（Cohort提取、预处理、特征与标签引擎、模型产物结构）全部写入 `SQLite3` 独立数据库（如 `DIC.db`, `HELLP.db`）。
- **完全解耦的控制层**：所有涉及到模型推断、 SHAP 可解释性值动态计算核心引擎等业务处理流，均由 `predict_business_logic.py` 承载。
- **UI 瘦身框架**：`dashboard_components/` 下属组件仅负责调用业务中间层与依赖 `st.plot`，确保前端页面不掺杂深层业务计算模块 (遵循 DRY 单源原则)。

## 快速开始 (Quick Start)

### 1. 安装依赖
```bash
pip install -r requirements.txt
# 核心依赖包含 streamlit, shap, pandas, lifelines, miceforest 等
```

### 2. 执行模型自动管线 (Backend ML Pipeline)
系统内置流水线将执行：清洗、插补、特征衍生、网格调参、模型训练与评估，并将全量数据写入 `SQLite3`。
```bash
python run_split_pipeline.py
```
*(注：可通过查阅 `pipeline.py` 修改内部参数以适应不同疾病目标的预处理构建）*

### 3. 启动交互式控制台 (Frontend Streamlit)
```bash
streamlit run dashboard.py
```

## 目录结构 (Directory Structure)

```text
├── data/                        # 原始 CSV/Excel 病历数据存储
├── docs/                        # 案例文档与系统设计书
├── dashboard.py                 # Streamlit UI 入口文件
├── dashboard_components/        # 解耦的 UI 渲染组件库 (DRY 原则)
│   ├── overview_page.py
│   ├── patient_view.py
│   └── ... 
├── config.py                    # 预设参数，囊括各类疾病的化验指标集及生理极值字典
├── data_preprocessing.py        # 异常值裁剪、分布校正与处理入口
├── feature_engineering.py       # MiceForest 插补、时序降维及衍生交互特征
├── label_engineering.py         # 包含 Hybrid Labelling 混合标签策略
├── model_training.py            # 支持 XGBoost/LGBM/Bayesian LR 与失衡数据处理
├── predict_business_logic.py    # ⚠️ 模型推断与 SHAP 分析的隔离业务逻辑层
├── model_evaluation.py          # Time-to-Event, Time Gain 与 校准度测算
├── pipeline.py                  # 将上述所有阶段链状执行的管线控制器
├── run_split_pipeline.py        # (自动化) 多病种模型拆分与批量流程运行器
└── utils.py                     # 全局通用工具与 DB 连接池
```

## 引用与致谢
本项目在 MIMIC-IV 官方文档及重症医学AI顶级会议论文（如处理序列时间插补及多数据库验证架构）的理论基础上构筑。