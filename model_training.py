"""
模型训练模块 - 凝血异常预测模型
包含XGBoost/LightGBM训练、不平衡处理、超参数优化等
"""

import pandas as pd
import numpy as np
from typing import Union, List, Tuple, Optional, Dict, Any
import pickle
import warnings
import os


# 机器学习库
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

# XGBoost和LightGBM
try:
    import xgboost as xgb
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost not installed. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    warnings.warn("LightGBM not installed. Install with: pip install lightgbm")

# 不平衡数据处理
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBALANCED_LEARN_AVAILABLE = True
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBALANCED_LEARN_AVAILABLE = True
except ImportError:
    IMBALANCED_LEARN_AVAILABLE = False
    warnings.warn("imbalanced-learn not installed. Install with: pip install imbalanced-learn")

# STraTS / PyTorch
from config import USE_PYTORCH

if USE_PYTORCH:
    try:
        import torch
        from torch.utils.data import DataLoader
        from strats_model import STraTSModel, STraTSDataset
        STRATS_AVAILABLE = True
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    except ImportError:
        STRATS_AVAILABLE = False
        warnings.warn("torch not installed. STraTS model will not be available.")
        DEVICE = 'cpu'
else:
    STRATS_AVAILABLE = False
    DEVICE = 'cpu'


from config import MODEL_CONFIG, MODEL_PARAMS, RANDOM_SEED
from utils import log_message, ensure_dir


class CoagulationPredictor:
    """凝血异常预测模型训练器"""
    
    def __init__(self,
                 model_type: str = 'xgboost',
                 params: Optional[Dict] = None,
                 verbose: bool = True):
        """
        初始化
        
        Args:
            model_type: 模型类型 ('xgboost' 或 'lightgbm')
            params: 模型参数字典
            verbose: 是否打印详细信息
        """
        self.model_type = model_type
        self.verbose = verbose
        self.model = None
        self.feature_names = None
        self.label_encoder = LabelEncoder()
        self.cp_threshold = None  # Conformal Prediction threshold
        
        # 设置参数
        if params is None:
            if model_type == 'xgboost':
                self.params = MODEL_PARAMS.get('xgboost', {}).copy()
            elif model_type == 'lightgbm':
                self.params = MODEL_PARAMS.get('lightgbm', {}).copy()
            elif model_type == 'strats':
                self.params = MODEL_PARAMS.get('strats', {
                    'epochs': 10,
                    'batch_size': 32,
                    'learning_rate': 1e-3,
                    'd_model': 64,
                    'nhead': 4,
                    'd_model': 64,
                    'nhead': 4,
                    'num_layers': 2,
                    'dropout': 0.1
                }).copy()
            elif model_type == 'logistic_regression':
                 self.params = MODEL_PARAMS.get('logistic_regression', {}).copy()
            elif model_type == 'bayesian_lr':
                 self.params = MODEL_PARAMS.get('bayesian_lr', {
                     'l1_ratio': 0.0,
                     'C': 0.1,  # Strong regularization = tight Gaussian prior
                     'solver': 'saga',
                     'max_iter': 2000,
                     'class_weight': 'balanced'
                 }).copy()
            elif model_type == 'stacking':
                 self.params = MODEL_PARAMS.get('stacking', {}).copy()
            else:
                raise ValueError(f"Unknown model type: {model_type}")

        else:
            self.params = params
    
    def handle_imbalance(self,
                        X: pd.DataFrame,
                        y: pd.Series,
                        method: str = 'smote') -> Tuple[pd.DataFrame, pd.Series]:
        """
        处理类别不平衡
        
        方法:
        1. SMOTE: 合成少数类过采样
        2. undersample: 随机欠采样多数类
        3. combined: SMOTE + 欠采样
        
        Args:
            X: 特征矩阵
            y: 标签
            method: 处理方法
        
        Returns:
            (重采样后的X, 重采样后的y)
        """
        if not IMBALANCED_LEARN_AVAILABLE:
            log_message("imbalanced-learn not available, skipping resampling", self.verbose)
            return X, y
        
        log_message(f"Handling class imbalance using '{method}'...", self.verbose)
        
        # 统计原始分布
        unique, counts = np.unique(y, return_counts=True)
        log_message(f"  Original distribution: {dict(zip(unique, counts))}", self.verbose)
        
        if method == 'smote':
            sampler = SMOTE(
                k_neighbors=MODEL_PARAMS.get('imbalance', {}).get('smote_k_neighbors', 5),
                random_state=RANDOM_SEED
            )
        elif method == 'undersample':
            sampler = RandomUnderSampler(random_state=RANDOM_SEED)
        elif method == 'combined':
            sampler = ImbPipeline([
                ('smote', SMOTE(
                    k_neighbors=MODEL_PARAMS.get('imbalance', {}).get('smote_k_neighbors', 5),
                    random_state=RANDOM_SEED
                )),
                ('undersample', RandomUnderSampler(random_state=RANDOM_SEED))
            ])
        elif method == 'class_weight':
            # Do nothing to data, weight handles it in training
            return X, y
        else:
            log_message(f"Unknown imbalance handling method: {method}", self.verbose)
            return X, y
        
        try:
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
            # 统计重采样后分布
            unique_new, counts_new = np.unique(y_resampled, return_counts=True)
            log_message(f"  Resampled distribution: {dict(zip(unique_new, counts_new))}", self.verbose)
            
            return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)
        
        except Exception as e:
            log_message(f"Resampling failed: {e}. Using original data.", self.verbose)
            return X, y
    
    def train(self,
             X_train: pd.DataFrame,
             y_train: pd.Series,
             X_val: Optional[pd.DataFrame] = None,
             y_val: Optional[pd.Series] = None,
             handle_imbalance: bool = True,
             imbalance_method: str = 'smote') -> None:
        """
        训练模型
        
        Args:
            X_train: 训练集特征
            y_train: 训练集标签
            X_val: 验证集特征
            y_val: 验证集标签
            handle_imbalance: 是否处理类别不平衡
            imbalance_method: 不平衡处理方法
        """
        log_message("="*60, self.verbose)
        log_message(f"Training {self.model_type} model...", self.verbose)
        log_message("="*60, self.verbose)
        
        # Common cleanup for Tree Models (Drop IDs)
        # FIX: Drop IDs FIRST for Tree Models to avoid:
        # 1. Including them in feature_names (causing alignment bug in importance plot)
        # 2. SMOTE generating fake IDs
        if self.model_type in ['xgboost', 'lightgbm', 'logistic_regression', 'bayesian_lr', 'stacking']:
            cols_to_drop = ['patientunitstayid', 'labresultoffset', 'time']
            X_train = X_train.drop(columns=[c for c in cols_to_drop if c in X_train.columns], errors='ignore')
            if X_val is not None:
                X_val = X_val.drop(columns=[c for c in cols_to_drop if c in X_val.columns], errors='ignore')

            if X_val is not None:
                X_val = X_val.drop(columns=[c for c in cols_to_drop if c in X_val.columns], errors='ignore')
        
        # Robustness: Convert object columns to numeric (coerce errors to NaN)
        # This handles cases where a feature column is all NaNs and pandas inferred 'object' type
        for col in X_train.select_dtypes(include=['object']).columns:
            log_message(f"Warning: Column {col} is object type. Converting to numeric.", self.verbose)
            X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
            
        if X_val is not None:
             for col in X_val.select_dtypes(include=['object']).columns:
                X_val[col] = pd.to_numeric(X_val[col], errors='coerce')

        # 保存特征名称
        self.feature_names = X_train.columns.tolist()
        
        # 处理类别不平衡
        # Skip for STraTS to avoid messing up patient structure/IDs and because we want sequences
        if handle_imbalance and self.model_type != 'strats':
            try:
                X_train, y_train = self.handle_imbalance(
                    X_train, y_train, method=imbalance_method
                )
            except Exception as e:
                log_message(f"Imbalance handling failed: {e}. Proceeding with original data.", self.verbose)

        # For Logistic Regression or Stacking, we must fill NaNs (imputation should be done, but safety)
        if self.model_type in ['logistic_regression', 'bayesian_lr', 'stacking']:
             if X_train.isnull().any().any():
                 log_message("Warning: NaNs found for linear/stacking model. Filling with 0 (assuming standardized).", self.verbose)
                 X_train = X_train.fillna(0)
             if X_val is not None and X_val.isnull().any().any():
                 X_val = X_val.fillna(0)

        # Ensure y_train is Series/array and not index-mismatched after potential resampling failure or skip
        # (Though handle_imbalance returns aligned X,y)

        
        # 准备数据
        if self.model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost is not installed")
            
            dtrain = xgb.DMatrix(X_train, label=y_train)
            
            if X_val is not None and y_val is not None:
                dval = xgb.DMatrix(X_val, label=y_val)
                evals = [(dtrain, 'train'), (dval, 'val')]
            else:
                evals = [(dtrain, 'train')]
            
            # 训练
            self.model = xgb.train(
                self.params,
                dtrain,
                num_boost_round=self.params.get('n_estimators', 100),
                evals=evals,
                early_stopping_rounds=20,
                verbose_eval=10 if self.verbose else False
            )
        
        elif self.model_type == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM is not installed")
            
            dtrain = lgb.Dataset(X_train, label=y_train)
            
            if X_val is not None and y_val is not None:
                dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
                callbacks = [lgb.early_stopping(20), lgb.log_evaluation(10 if self.verbose else 0)]
            else:
                dval = None
                callbacks = [lgb.log_evaluation(10 if self.verbose else 0)]
            
            # 训练
            self.model = lgb.train(
                self.params,
                dtrain,
                num_boost_round=self.params.get('n_estimators', 100),
                valid_sets=[dtrain, dval] if dval else [dtrain],
                valid_names=['train', 'val'] if dval else ['train'],
                callbacks=callbacks
            )

        elif self.model_type in ['logistic_regression', 'bayesian_lr']:
            
            # Sklearn doesn't support eval_set in fit() for basic split usually, 
            # but we can just fit on train.
            # Using 'balanced' class_weight if configured.
            
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline
            
            # Use a pipeline to scale data according to warnings
            self.model = make_pipeline(StandardScaler(), LogisticRegression(**self.params))
            self.model.fit(X_train, y_train)
            
            if X_val is not None and y_val is not None:
                val_score = self.model.score(X_val, y_val) # Accuracy
                # Prob score
                val_proba = self.model.predict_proba(X_val)[:, 1]
                val_auc = roc_auc_score(y_val, val_proba)
                log_message(f"{self.model_type} Val AUC: {val_auc:.4f}", self.verbose)
        
        elif self.model_type == 'stacking':
            log_message("Initializing StackingClassifier (Level 0: XGB, LGBM, LR)...", self.verbose)
            
            estimators = []
            if XGBOOST_AVAILABLE:
                estimators.append(('xgb', XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, n_jobs=-1, random_state=42)))
            if LIGHTGBM_AVAILABLE:
                estimators.append(('lgb', LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, n_jobs=-1, random_state=42)))
                
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline
            
            estimators.append(('lr', make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))))
            
            if not estimators:
                raise ValueError("No base estimators available for stacking.")
                
            self.model = StackingClassifier(
                estimators=estimators,
                final_estimator=make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=0.0, C=1.0, random_state=42)),
                cv=5,
                n_jobs=-1,
                verbose=1 if self.verbose else 0
            )
            self.model.fit(X_train, y_train)
            
            if X_val is not None and y_val is not None:
                val_proba = self.model.predict_proba(X_val)[:, 1]
                val_auc = roc_auc_score(y_val, val_proba)
                log_message(f"Stacking Ensemble Val AUC: {val_auc:.4f}", self.verbose)
        
        elif self.model_type == 'strats':
            if not STRATS_AVAILABLE:
                raise ImportError("PyTorch/STraTS not available")
            
            # Prepare data for STraTS (Group by patient)
            log_message("Preparing data for STraTS (Grouping by patient)...", self.verbose)
            # Prepare data for STraTS (Group by patient)
            log_message("Preparing data for STraTS (Grouping by patient)...", self.verbose)
            X_train_seq, y_train_seq, _ = self._prepare_strats_data(X_train, y_train)
            
            if X_val is not None:
                X_val_seq, y_val_seq, _ = self._prepare_strats_data(X_val, y_val)
                val_dataset = STraTSDataset(X_val_seq, y_val_seq)
                val_loader = DataLoader(val_dataset, batch_size=self.params['batch_size'])
            
            train_dataset = STraTSDataset(X_train_seq, y_train_seq)
            train_loader = DataLoader(train_dataset, batch_size=self.params['batch_size'], shuffle=True)
            
            # Init Model
            num_features = X_train_seq[0].shape[1]
            self.model = STraTSModel(
                num_features=num_features,
                d_model=self.params.get('d_model', 64),
                nhead=self.params.get('nhead', 4),
                num_layers=self.params.get('num_layers', 2),
                dropout=self.params.get('dropout', 0.1)
            ).to(DEVICE)
            
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.get('learning_rate', 1e-3))
            criterion = torch.nn.BCELoss()
            
            # Training Loop
            epochs = self.params.get('epochs', 10)
            log_message(f"Training STraTS for {epochs} epochs on {DEVICE}...", self.verbose)
            
            for epoch in range(epochs):
                self.model.train()
                total_loss = 0
                for batch in train_loader:
                    bx = batch['x'].to(DEVICE)
                    bmask = batch['mask'].to(DEVICE)
                    by = batch['y'].to(DEVICE).unsqueeze(1)
                    
                    optimizer.zero_grad()
                    out = self.model(bx, bmask)
                    loss = criterion(out, by)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(train_loader)
                
                # Validation
                val_metrics = ""
                if X_val is not None:
                    self.model.eval()
                    val_preds = []
                    val_targets = []
                    with torch.no_grad():
                        for batch in val_loader:
                            bx = batch['x'].to(DEVICE)
                            bmask = batch['mask'].to(DEVICE)
                            by = batch['y'].to(DEVICE)
                            out = self.model(bx, bmask)
                            val_preds.extend(out.cpu().numpy().flatten())
                            val_targets.extend(by.cpu().numpy())
                    
                    val_auc = roc_auc_score(val_targets, val_preds)
                    val_metrics = f"Val AUC: {val_auc:.4f}"
                
                log_message(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | {val_metrics}", self.verbose)

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        
        log_message("Training complete!", self.verbose)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
        
        Returns:
            预测标签
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
        
        Returns:
            正类概率
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if self.model_type == 'xgboost':
            # Remove ID columns
            cols_to_drop = ['patientunitstayid', 'labresultoffset', 'time']
            X_clean = X.drop(columns=[c for c in cols_to_drop if c in X.columns], errors='ignore')
            
            # Robustness: numeric conversion
            for col in X_clean.select_dtypes(include=['object']).columns:
                X_clean[col] = pd.to_numeric(X_clean[col], errors='coerce')
            
            # Feature alignment: ensure prediction features match training features
            if self.feature_names:
                missing_cols = set(self.feature_names) - set(X_clean.columns)
                for col in missing_cols:
                    X_clean[col] = 0
                X_clean = X_clean[self.feature_names]
                
            dtest = xgb.DMatrix(X_clean)
            return np.clip(self.model.predict(dtest), 0.0, 1.0)
        elif self.model_type == 'lightgbm':
            # Remove ID columns for prediction if they strictly exist
            cols_to_drop = ['patientunitstayid', 'labresultoffset', 'time']
            X_clean = X.drop(columns=[c for c in cols_to_drop if c in X.columns], errors='ignore')
            
            # Robustness
            for col in X_clean.select_dtypes(include=['object']).columns:
                X_clean[col] = pd.to_numeric(X_clean[col], errors='coerce')
            
            # Feature alignment: ensure prediction features match training features
            if self.feature_names:
                missing_cols = set(self.feature_names) - set(X_clean.columns)
                for col in missing_cols:
                    X_clean[col] = 0
                X_clean = X_clean[self.feature_names]
                
            return np.clip(self.model.predict(X_clean), 0.0, 1.0)
        
        elif self.model_type in ['logistic_regression', 'bayesian_lr']:
             cols_to_drop = ['patientunitstayid', 'labresultoffset', 'time']
             X_clean = X.drop(columns=[c for c in cols_to_drop if c in X.columns], errors='ignore')
             X_clean = X_clean.fillna(0)
             
             # Robustness
             for col in X_clean.select_dtypes(include=['object']).columns:
                X_clean[col] = pd.to_numeric(X_clean[col], errors='coerce')
                
             return self.model.predict_proba(X_clean)[:, 1]
             
        elif self.model_type == 'stacking':
             cols_to_drop = ['patientunitstayid', 'labresultoffset', 'time']
             X_clean = X.drop(columns=[c for c in cols_to_drop if c in X.columns], errors='ignore')
             X_clean = X_clean.fillna(0)
             
             for col in X_clean.select_dtypes(include=['object']).columns:
                X_clean[col] = pd.to_numeric(X_clean[col], errors='coerce')
                
             return self.model.predict_proba(X_clean)[:, 1]
            
        elif self.model_type == 'strats':
            self.model.eval()
            X_seq, _, _ = self._prepare_strats_data(X)
            dataset = STraTSDataset(X_seq, np.zeros(len(X_seq))) # Dummy labels
            loader = DataLoader(dataset, batch_size=self.params.get('batch_size', 32), shuffle=False)
            
            preds = []
            with torch.no_grad():
                for batch in loader:
                    bx = batch['x'].to(DEVICE)
                    bmask = batch['mask'].to(DEVICE)
                    out = self.model(bx, bmask)
                    preds.extend(out.cpu().numpy().flatten())
            
            # Important: STraTS returns one prediction PER PATIENT.
            # But predict_proba is expected to return one prediction PER ROW of input X?
            # Or does the evaluator handle per-patient predictions?
            # If X passed here is the full dataframe (N_rows), but we aggregated to N_patients.
            # We need to map back the predictions to the original rows? 
            # OR, we assume the pipeline evaluates on a per-patient basis (which is true for Step 7 usually?)
            # Actually, standard sklearn pipeline expects predict_proba to return array len(X).
            
            # If we aggregated, we have fewer predictions than rows.
            # We must broadcast the patient prediction to all their rows.
            
            patient_preds = dict(zip([x for x in X['patientunitstayid'].unique()], preds))
            
            # Map back to original rows
            # We need to ensure that EVERY patient in X has a prediction.
            # Since we iterated over X to create batches (via _prepare_strats_data on X),
            # efficient mapping:
            
            # Predict for ALL patients in X
            # _prepare_strats_data returns unique patients list implicitly by order? 
            # No, it returns X_grouped, y_grouped. We need patient IDs corresponding to X_grouped.
            
            # Re-run preparation to get IDs (optimized: _prepare returns IDs now)
            X_seq, _, patient_ids_seq = self._prepare_strats_data(X)
            
            dataset = STraTSDataset(X_seq, np.zeros(len(X_seq)))
            loader = DataLoader(dataset, batch_size=self.params.get('batch_size', 32), shuffle=False)
            
            preds = []
            with torch.no_grad():
                for batch in loader:
                    bx = batch['x'].to(DEVICE)
                    bmask = batch['mask'].to(DEVICE)
                    out = self.model(bx, bmask)
                    preds.extend(out.cpu().numpy().flatten())
            
            # Map ID -> Pred
            pred_map = dict(zip(patient_ids_seq, preds))
            
            # Broadcast to X rows
            final_preds = X['patientunitstayid'].map(pred_map).fillna(0).values
            
            return np.clip(final_preds, 0.0, 1.0)
            
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def cross_validate(self,
                      X: pd.DataFrame,
                      y: pd.Series,
                      n_splits: int = 5,
                      metric: str = 'roc_auc') -> Dict[str, float]:
        """
        交叉验证
        
        Args:
            X: 特征矩阵
            y: 标签
            n_splits: 折数
            metric: 评估指标
        
        Returns:
            评估结果字典
        """
        log_message(f"Performing {n_splits}-fold cross-validation...", self.verbose)
        
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_SEED
        )
        
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_val_fold = y.iloc[val_idx]
            
            # 训练
            self.train(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
            
            # 预测
            y_pred_proba = self.predict_proba(X_val_fold)
            
            # 评估
            if metric == 'roc_auc':
                score = roc_auc_score(y_val_fold, y_pred_proba)
            elif metric == 'average_precision':
                score = average_precision_score(y_val_fold, y_pred_proba)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            scores.append(score)
            log_message(f"  Fold {fold+1}: {metric} = {score:.4f}", self.verbose)
        
        results = {
            f'{metric}_mean': np.mean(scores),
            f'{metric}_std': np.std(scores),
            f'{metric}_scores': scores
        }
        
        log_message(
            f"Cross-validation results: {metric} = {results[f'{metric}_mean']:.4f} "
            f"(± {results[f'{metric}_std']:.4f})",
            self.verbose
        )
        
        return results
    
    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        获取特征重要性
        
        Args:
            importance_type: 重要性类型 ('gain', 'weight', 'cover')
        
        Returns:
            特征重要性数据框
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if self.model_type == 'xgboost':
            importance_dict = self.model.get_score(importance_type=importance_type)
        elif self.model_type == 'lightgbm':
            importance_dict = dict(zip(
                self.feature_names,
                self.model.feature_importance(importance_type=importance_type)
            ))
        elif self.model_type == 'strats':
            log_message("STraTS model does not support feature importance. Returning empty.", self.verbose)
            importance_dict = {}
        elif self.model_type in ['logistic_regression', 'bayesian_lr']:
            from sklearn.pipeline import Pipeline
            if isinstance(self.model, Pipeline):
                coef = self.model[-1].coef_[0]
            else:
                coef = self.model.coef_[0]
                
            importance_dict = dict(zip(
                self.feature_names,
                coef
            ))
        elif self.model_type == 'stacking':
            # Stacking classifier does not have direct feature importance for the original features
            # We can extract the coefs of the final meta-learner if needed, 
            # or the importance of a specific base classifier.
            # Returning base XGBoost importance as proxy if available
            log_message("Extracting feature importance from base XGB/LGBM model in stacking ensemble...", self.verbose)
            importance_dict = {}
            for name, est in self.model.named_estimators_.items():
                if hasattr(est, 'feature_importances_'):
                    importance_dict = dict(zip(self.feature_names, est.feature_importances_))
                    break
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Handle empty importance dictionary
        if not importance_dict:
            log_message("Warning: Feature importance dictionary is empty. Returning empty DataFrame.", self.verbose)
            return pd.DataFrame(columns=['feature', 'importance'])
        
        # 转换为DataFrame
        importance_df = pd.DataFrame([
            {'feature': k, 'importance': v}
            for k, v in importance_dict.items()
        ]).sort_values('importance', ascending=False)
        
        return importance_df

    def calibrate_conformal(self, X_calib: pd.DataFrame, y_calib: pd.Series, alpha: float = 0.1) -> float:
        """
        Calibrate Conformal Prediction scores using a calibration set.
        
        Args:
            X_calib: Calibration features
            y_calib: Calibration labels
            alpha: Error rate (e.g. 0.1 for 90% confidence interval)
            
        Returns:
            The non-conformity threshold.
        """
        log_message(f"Calibrating Conformal Prediction with alpha={alpha}...", self.verbose)
        if self.model is None:
            raise ValueError("Model not trained yet")
            
        calib_probs = self.predict_proba(X_calib)
        # Non-conformity score: 1 - prob[true_class]
        scores = 1.0 - np.where(y_calib == 1, calib_probs, 1.0 - calib_probs)
        
        n = len(y_calib)
        q_level = np.ceil((n + 1) * (1 - alpha)) / n
        self.cp_threshold = np.quantile(scores, min(q_level, 1.0))
        
        log_message(f"Conformal Calibration complete. Threshold: {self.cp_threshold:.4f}", self.verbose)
        return self.cp_threshold
        
    def predict_conformal(self, X: pd.DataFrame) -> List[List[int]]:
        """
        Predict sets of classes satisfying the calibrated confidence bound.
        
        Args:
            X: Features
            
        Returns:
            List of prediction sets (e.g., [0], [1], or [0, 1])
        """
        if self.cp_threshold is None:
            raise ValueError("Conformal threshold not calibrated. Call calibrate_conformal first.")
            
        probs = self.predict_proba(X)
        prediction_sets = []
        
        for p in probs:
            set_i = []
            # Class 0 score: 1 - (1 - p) = p. If score <= threshold, include 0.
            if p <= self.cp_threshold:
                set_i.append(0)
            # Class 1 score: 1 - p. If score <= threshold, include 1.
            if 1.0 - p <= self.cp_threshold:
                set_i.append(1)
            prediction_sets.append(set_i)
            
        return prediction_sets
    
    def save_model(self, filepath: str) -> None:
        """
        保存模型
        
        Args:
            filepath: 保存路径
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        ensure_dir(os.path.dirname(filepath))
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'params': self.params,
            'feature_names': self.feature_names,
            'cp_threshold': self.cp_threshold
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        log_message(f"Model saved to {filepath}", self.verbose)
    
    def load_model(self, filepath: str) -> None:
        """
        加载模型
        
        Args:
            filepath: 模型路径
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.params = model_data['params']
        self.feature_names = model_data['feature_names']
        self.cp_threshold = model_data.get('cp_threshold', None)
        
        log_message(f"Model loaded from {filepath}", self.verbose)

    def _prepare_strats_data(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Tuple[List[np.ndarray], List[float], List[Any]]:
        """
        Helper to group data by patient for STraTS
        Returns: (X_grouped_seqs, y_grouped_labels, patient_ids)
        """
        if 'patientunitstayid' not in X.columns:
            raise ValueError("Input X must contain 'patientunitstayid' for STraTS model")
            
        # Optimization: use copy only if needed, but here we modify structure so separate DF is good.
        # But for huge data, maybe optimize?
        X_w_target = X.copy()
        
        # Attach label if present
        if y is not None:
             # Ensure y alignment
             X_w_target['__target__'] = y.values
             
        # Sort
        time_col = 'time' if 'time' in X_w_target.columns else 'labresultoffset'
        if time_col in X_w_target.columns:
             X_w_target = X_w_target.sort_values(['patientunitstayid', time_col])
        else:
             X_w_target = X_w_target.sort_values(['patientunitstayid'])
             
        # Fill NaNs
        X_w_target = X_w_target.fillna(0)
             
        # Feature columns (exclude IDs and targets)
        exclude_cols = {'patientunitstayid', 'labresultoffset', 'time', '__target__', 'split_group'}
        feature_cols = [c for c in X_w_target.columns if c not in exclude_cols]
        
        # GroupBy
        # This can be slow. Optimized approach: convert to numpy and split by ID change indices.
        # But for readability and robustness, groupby is fine for now.
        
        grouped_X = []
        grouped_y = []
        patient_ids = []
        
        # If we have targets, we want to extract them per patient.
        # Assuming 1 label per patient (classification target is patient-level or outcome)
        # If per-timestep, STraTS logic needs adjustment (seq-to-seq). Here assuming seq-to-label.
        
        for pid, group in X_w_target.groupby('patientunitstayid'):
            patient_ids.append(pid)
            g_x = group[feature_cols].values
            grouped_X.append(g_x)
            
            if y is not None:
                # Take majority or max or first? Usually target is same for all rows of patient.
                # Use Max to capture 'any positive'
                t = group['__target__'].max() 
                grouped_y.append(1.0 if t > 0.5 else 0.0)
            else:
                grouped_y.append(0.0)

        return grouped_X, grouped_y, patient_ids



# ========== 便捷函数 ==========

def train_coagulation_model(X_train: pd.DataFrame,
                           y_train: pd.Series,
                           X_val: Optional[pd.DataFrame] = None,
                           y_val: Optional[pd.Series] = None,
                           model_type: str = 'xgboost',
                           verbose: bool = True) -> CoagulationPredictor:
    """
    训练凝血预测模型的便捷函数
    
    Args:
        X_train: 训练集特征
        y_train: 训练集标签
        X_val: 验证集特征
        y_val: 验证集标签
        model_type: 模型类型
        verbose: 是否打印详细信息
    
    Returns:
        训练好的模型
    """
    
    predictor = CoagulationPredictor(model_type=model_type, verbose=verbose)
    predictor.train(X_train, y_train, X_val, y_val)
    
    return predictor
