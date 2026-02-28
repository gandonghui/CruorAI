"""
配置文件 - 凝血异常预测模型
包含所有阈值、参数设置和常量定义
"""

# ========== 生理学阈值 ==========
PHYSIOLOGICAL_RANGES = {
    # 血液学指标
    'platelets': (0, 1500),  # x 10⁹/L
    'Hgb': (0, 25),  # g/dL
    'Hct': (0, 70),  # %
    'RBC': (0, 10),  # x 10¹²/L
    'WBC': (0, 100),  # x 10⁹/L
    
    # 凝血功能指标
    'PT': (0, 150),  # seconds
    'PTT': (0, 300),  # seconds
    'PT - INR': (0, 20),
    'fibrinogen': (0, 1000),  # mg/dL
    'D-dimer': (0, 20000),  # ng/mL
    
    # 肝功能指标
    'ALT': (0, 5000),  # U/L
    'AST': (0, 5000),  # U/L
    'total bilirubin': (0, 50),  # mg/dL
    'direct bilirubin': (0, 30),  # mg/dL
    'LDH': (0, 5000),  # U/L
    
    # 心脏标志物
    'troponin - I': (0, 100),  # ng/mL
    'troponin - T': (0, 100),  # ng/mL
    'BNP': (0, 10000),  # pg/mL
    
    # 生命体征
    'temperature': (30, 45),  # °C
    'heart rate': (0, 300),  # bpm
    'respiratory rate': (0, 100),  # /min
    'systolic BP': (0, 300),  # mmHg
    'diastolic BP': (0, 200),  # mmHg
    'SpO2': (0, 100),  # %
    
    # 酸碱平衡
    'pH': (6.5, 8.0),
    'lactate': (0, 30),  # mmol/L
}

# ========== 单位转换映射 ==========
UNIT_CONVERSIONS = {
    # 血红蛋白: g/L -> g/dL
    'Hgb': {
        'g/L': lambda x: x / 10,
        'g/dL': lambda x: x,
    },
    # 血小板: 不同表示方式
    'platelets': {
        'x 1000': lambda x: x,
        'x 10^9/L': lambda x: x,
        '/uL': lambda x: x / 1000,
    },
    # 胆红素: umol/L -> mg/dL
    'total bilirubin': {
        'umol/L': lambda x: x * 0.0585,
        'mg/dL': lambda x: x,
    },
}

# ========== 时间对齐参数 ==========
RESAMPLING_CONFIG = {
    'grid_interval_hours': 1,  # 时间网格间隔(小时)
    'aggregation_method': 'worst',  # 'mean' 或 'worst'
    'observation_window_hours': 24,  # 观察窗口(小时)
}

# ========== 插值参数 ==========
INTERPOLATION_CONFIG = {
    'method': 'linear',  # 'linear' 或 'pchip'
    'max_gap_hours': 6,  # 最大插值间隔(超过此值不插值)
    'fill_edges': False,  # 是否在边缘外推
}

# ========== 缺失值处理策略 ==========
MISSING_VALUE_CONFIG = {
    'high_missing_threshold': 0.70,  # 极高缺失率阈值
    'medium_missing_threshold': 0.20,  # 中等缺失率阈值
    'locf_decay_hours': 24,  # LOCF时间衰减周期(小时)
    'create_missingness_indicators': True,  # 是否创建缺失指示符
}

# ========== 凝血相关关键指标 ==========
COAGULATION_LABS = [
    'platelets x 1000',
    'PT',
    'PTT',
    'PT - INR',
    'fibrinogen',
    'D-dimer',
    'RDW',
    'schistocytes',
    'procalcitonin', # PCT
]

# HELLP综合征相关指标
HELLP_LABS = [
    'LDH', 'AST', 'ALT', 'total bilirubin', 'direct bilirubin',  # 肝功能/溶血
    'platelets x 1000',  # 血小板
    'haptoglobin',  # 溶血指标
    'uric acid',
]

# DIC (弥散性血管内凝血) 相关指标
DIC_LABS = [
    'platelets x 1000',
    'D-dimer',
    'fibrinogen',
    'PT', 'PT - INR',
    'protein C', 'protein S',
    'schistocytes',
    'RDW',
]

# VTE (静脉血栓栓塞) 相关指标
VTE_LABS = [
    'D-dimer',
    'PT', 'PTT',
    'troponin - I', 'troponin - T', 'BNP',  # 针对肺栓塞
]

# PPH (产后出血) 相关指标
PPH_LABS = [
    'platelets x 1000',
    'fibrinogen',
    'PT', 'PTT',
    'Hgb',
    'lactate',
]

# PH/PPH Legacy (Keeping for compatibility if needed, but pointing to PPH)
PH_LABS = PPH_LABS



# ========== 特征工程参数 ==========
FEATURE_CONFIG = {
    # 滑动窗口大小
    'window_sizes': [6, 12, 24],  # 小时
    
    # 动态特征计算
    'velocity_window_hours': 24,  # 速度计算窗口
    'acceleration_window_hours': 12,  # 加速度计算窗口
    
    # 关键动态特征
    'critical_dynamic_features': [
        'platelets x 1000',  # 血小板下降速率最重要
        'fibrinogen',
        'PT - INR',
    ],
    
    # 实验室特征策略
    'lab_selection': {
        'use_all_labs': True,  # 不限制实验室检测，使用所有可用lab
        'excluded_labs': [],
    }
}

# ========== 患者特征配置 ==========
PATIENT_FEATURE_CONFIG = {
    # 人口统计学特征
    'demographics': [
        'gender',
        'age', 
        'admissionheight',
        'admissionweight'
    ],
    
    # 非结构化/文本特征
    'text_features': ['apacheadmissiondx'],
    
    # 文本处理配置
    'text_processing': {
        'method': 'tfidf',
        'max_features': 50,  # 限制维度，避免稀疏
        'stop_words': 'english',
        'ngram_range': (1, 1),
    },
    
    # 年龄处理
    'age_processing': {
        'replace_gt_89': 90,  # '> 89' -> 90
    }
}

# ========== SOFA评分计算 ==========
SOFA_COAGULATION_SCORE = {
    # 基于血小板计数(x 10³/μL)
    'thresholds': [
        (150, float('inf'), 0),  # >=150: 0分
        (100, 150, 1),           # 100-149: 1分
        (50, 100, 2),            # 50-99: 2分
        (20, 50, 3),             # 20-49: 3分
        (0, 20, 4),              # <20: 4分
    ]
}

# ========== 休克指数阈值 ==========
SHOCK_INDEX_THRESHOLDS = {
    'normal': (0.5, 0.7),
    'at_risk': (0.7, 1.0),
    'shock': (1.0, float('inf')),
}

# ========== 标签定义 ==========
LABEL_CONFIG = {
    # ICD-10编码关键词
    'DIC_keywords': ['DIC', 'disseminated intravascular coagulation', 'coagulopathy'],
    'SIC_keywords': ['sepsis', 'septic shock', 'coagulopathy'],
    'TIC_keywords': ['trauma', 'coagulopathy'],
    'HELLP_keywords': ['HELLP'],
    'PPH_keywords': ['postpartum', 'hemorrhage'],
    'VTE_keywords': ['DVT', 'deep vein thrombosis', 'pulmonary embolism'],
    
    # 可计算表型(Computable Phenotype)
    'DIC_phenotype': {
        'platelet_threshold': 50,  # x 10³/μL
        'PT_INR_threshold': 1.5,
        'fibrinogen_threshold': 100,  # mg/dL
    },
    'HELLP_phenotype': {
        'AST_threshold': 70,
        'LDH_threshold': 600,
        'platelet_threshold': 100
    },
    'TIC_phenotype': {
        'INR_threshold': 1.5,
        'fibrinogen_threshold': 150 # 1.5g/L -> 150mg/dL
    },
    'PPH_phenotype': {
        'fibrinogen_threshold': 200 # 2g/L -> 200mg/dL
    }
}

# -------------------------------------------------------------------
# Model Training Configuration
# -------------------------------------------------------------------
USE_PYTORCH = False  # Set to True to enable PyTorch and STraTS model

MODEL_CONFIG = {
    'test_size': 0.2,
    'val_size': 0.1,
    'random_state': 42,
    'early_stopping_rounds': 50,
    'verbose': True
}

MODEL_PARAMS = {
    'xgboost': {
        'scale_pos_weight': 10,
        'max_depth': 6,
        'learning_rate': 0.05,
        'n_estimators': 300
    },
    'lightgbm': {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'num_leaves': 31,
        'random_state': 42,
        'n_jobs': -1,
        'metric': 'auc',
    },
    'logistic_regression': {
        'l1_ratio': 0.0,
        'C': 1.0,
        'solver': 'saga',
        'max_iter': 2000,
        'class_weight': 'balanced',
        'random_state': 42,
    },
    'bayesian_lr': {
        'l1_ratio': 0.0,
        'C': 0.1,  # Strong regularization = tight Gaussian prior
        'solver': 'saga',
        'max_iter': 2000,
        'class_weight': 'balanced',
        'random_state': 42,
    },
    'stacking': {
        # Base estimators use their defaults or optimized params. Meta-learner parameters could be specified here.
    },
    
    'cv': {
        'n_splits': 5,
        'shuffle': True,
        'random_state': 42,
    },
    
    'imbalance': {
        'method': 'smote',  # 'smote', 'class_weight', 'focal_loss'
        'smote_k_neighbors': 5,
        'class_weight': 'balanced',
    },
    
    'strats': {
        'epochs': 20,
        'batch_size': 32,
        'learning_rate': 0.001,
        'd_model': 64,
        'nhead': 4,
        'num_layers': 2,
        'dropout': 0.1,
        'enc_dropout': 0.1,
    }
}

# -------------------------------------------------------------------
# Optuna Optimization Configuration
# -------------------------------------------------------------------
OPTUNA_CONFIG = {
    'n_trials': 50,
    'direction': 'maximize',
    'metric': 'val_auc',  # Optimization metric
    
    'xgboost': {
        'max_depth': (3, 10),
        'learning_rate': (0.01, 0.3),
        'n_estimators': (100, 500),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'min_child_weight': (1, 10),
        'gamma': (0, 5),
        'reg_alpha': (0, 5),
        'reg_lambda': (0, 5),
        'scale_pos_weight': (1, 20),
    },
    
    'lightgbm': {
        'num_leaves': (20, 150),
        'max_depth': (3, 12),
        'learning_rate': (0.01, 0.3),
        'n_estimators': (100, 500),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'min_child_samples': (10, 100),
        'reg_alpha': (0, 5),
        'reg_alpha': (0, 5),
        'reg_lambda': (0, 5),
    },
    
    'logistic_regression': {
        'C': (0.001, 100.0),
        'l1_ratio': (0.0, 1.0), # For elasticnet
    },
    
    'bayesian_lr': {
        'C': (0.001, 1.0), # Small C = strong L2 prior
    },
    
    'strats': {
        'learning_rate': (1e-4, 1e-2),
        'd_model': [32, 64, 128],
        'nhead': [2, 4, 8],
        'num_layers': [1, 2, 3, 4],
        'dropout': (0.1, 0.5),
        'batch_size': [16, 32, 64],
    }
}


# -------------------------------------------------------------------
# Disease Definition Configuration
# -------------------------------------------------------------------
DISEASE_CRITERIA = {
    'PH': {
        'gender': 'Female',
        'age_min': 15,
        'age_max': 50,
        'search_phrases': ['postpartum hemorrhage', 'post-partum hemorrhage'], 
        'keywords': ['postpartum', 'hemorrhage'], # Backup broad keywords
        'excluded_keywords': [],
        'lab_criteria': {}
    },
    'HELLP': {
        'gender': 'Female',
        'age_min': 15,
        'age_max': 50,
        'keywords': ['HELLP'],
        'excluded_keywords': []
    },
    'DIC': {
        'gender': None,
        'age_min': 0,
        'age_max': 120,
        'keywords': ['DIC', 'disseminated intravascular coagulation', 'coagulopathy'],
        'excluded_keywords': [],
        'phenotype': {
            'ISTH_score_min': 5,
            'or_criteria': {
                'treatment': ['transfusion', 'cryoprecipitate'],
                'platelets_max': 50
            }
        }
    },
    'VTE': {
        'gender': None,
        'age_min': 0,
        'age_max': 120,
        'keywords': ['DVT', 'deep vein thrombosis', 'pulmonary embolism'],
        'excluded_keywords': []
    }
}

# ========== 评估指标 ==========
EVALUATION_CONFIG = {
    'primary_metric': 'auprc',  # 主要评估指标
    'secondary_metrics': ['auroc', 'f1', 'precision', 'recall'],
    
    'early_warning_windows': [4, 8, 12],  # 早期预警窗口(小时)
    
    'calibration_bins': 10,  # 校准曲线分箱数
}

# ========== 文件路径 ==========
FILE_PATHS = {
    'diagnosis': 'diagnosis.csv',
    'lab': 'lab.csv',
    'output_dir': 'output',
    'model_dir': 'models',
    'figure_dir': 'figures',
}

# ========== 其他设置 ==========
RANDOM_SEED = 42
VERBOSE = True
