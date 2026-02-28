"""
高级插值模块 (Advanced Imputation)
用于处理不同类型缺失机制的高级算法：MissForest, Gaussian Process, MICE
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict
import warnings

from utils import log_message

# 试图导入高级库
try:
    import miceforest as mf
    MICEFOREST_AVAILABLE = True
except ImportError:
    MICEFOREST_AVAILABLE = False
    warnings.warn("miceforest not installed. Install with: pip install miceforest")

try:
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer
    from sklearn.ensemble import RandomForestRegressor
    SKLEARN_IMPUTE_AVAILABLE = True
except ImportError:
    SKLEARN_IMPUTE_AVAILABLE = False
    
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    GP_AVAILABLE = True
except ImportError:
    GP_AVAILABLE = False

class AdvancedImputer:
    """高级缺失值插补处理器"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        
    def impute_missforest(self, df: pd.DataFrame, 
                          feature_cols: list, 
                          max_iter: int = 5) -> pd.DataFrame:
        """
        使用 MissForest (或 IterativeImputer) 填补 MAR 变量
        """
        log_message("Imputing missing values using MissForest/IterativeImputer...", self.verbose)
        df_imputed = df.copy()
        
        if len(feature_cols) == 0:
            return df_imputed
            
        valid_cols = [col for col in feature_cols if df_imputed[col].notna().any()]
        
        if len(valid_cols) == 0:
            warnings.warn("All features are 100% missing. Skipping Advanced Imputation.")
            return df_imputed
            
        data_to_impute = df_imputed[valid_cols]
        
        if MICEFOREST_AVAILABLE:
            try:
                kds = mf.ImputationKernel(
                    data_to_impute,
                    num_datasets=1,
                    random_state=42
                )
                kds.mice(max_iter)
                imputed_data = kds.complete_data(dataset=0)
                df_imputed.loc[:, valid_cols] = imputed_data
                return df_imputed
            except Exception as e:
                warnings.warn(f"miceforest failed: {e}. Falling back to sklearn IterativeImputer.")
                
        if SKLEARN_IMPUTE_AVAILABLE:
            imputer = IterativeImputer(
                estimator=RandomForestRegressor(n_estimators=10, random_state=42, n_jobs=-1),
                max_iter=max_iter,
                random_state=42
            )
            df_imputed.loc[:, valid_cols] = imputer.fit_transform(data_to_impute)
        else:
            warnings.warn("No MissForest equivalent available. Will leave features missing.")
            
        return df_imputed

    def impute_gaussian_process(self, df: pd.DataFrame, 
                                time_column: str,
                                value_column: str,
                                patient_id_column: str) -> pd.DataFrame:
        """
        使用高斯过程填补生命体征等连续时序特征
        """
        log_message(f"Imputing missing {value_column} using Gaussian Process...", self.verbose)
        if not GP_AVAILABLE:
            warnings.warn("Gaussian Process not available (check sklearn).")
            return df
            
        df_imputed = []
        kernel = 1.0 * RBF(length_scale=10.0) + WhiteKernel(noise_level=1)
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=0, normalize_y=True)
        
        for patient_id, group in df.groupby(patient_id_column):
            group = group.sort_values(time_column)
            mask_valid = group[value_column].notna()
            mask_missing = group[value_column].isna()
            
            if mask_missing.sum() == 0 or mask_valid.sum() < 3:
                df_imputed.append(group)
                continue
                
            X_train = group.loc[mask_valid, time_column].values.reshape(-1, 1)
            y_train = group.loc[mask_valid, value_column].values
            X_test = group.loc[mask_missing, time_column].values.reshape(-1, 1)
            
            try:
                gp.fit(X_train, y_train)
                y_pred = gp.predict(X_test)
                group.loc[mask_missing, value_column] = y_pred
            except Exception as e:
                # GP fitting can fail on degenerate data
                pass
                
            df_imputed.append(group)
            
        return pd.concat(df_imputed, ignore_index=True)
