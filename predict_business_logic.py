"""
predict_business_logic.py

分离UI层与业务处理逻辑的中间类，负责：
1. 模型特征处理与实时预测。
2. SHAP解释器的动态生成或加载。
"""

import pandas as pd
import numpy as np
import os
import sqlite3
import pickle

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from utils import log_message, load_artifact

class PredictionBusinessLogic:
    """预测与解释相关核心业务逻辑"""
    def __init__(self, conn: sqlite3.Connection):
        """
        初始化预测业务服务
        """
        self.conn = conn

    def get_model_prediction(self, model, X: pd.DataFrame) -> np.ndarray:
        """
        统一模型预测接口
        """
        if hasattr(model, 'predict_proba'):
            # Return probabilities of positive class
            return model.predict_proba(X)[:, 1]
        elif hasattr(model, 'predict'):
            return model.predict(X)
        else:
            raise ValueError("Model has neither predict_proba nor predict methods.")

    def get_shap_values_for_view(self, model_type: str):
        """
        从数据库或对象中获取 SHAP 值供视图层展示
        """
        if not SHAP_AVAILABLE:
            log_message("SHAP is not available. Cannot fetch values.")
            return None, None
            
        shap_values = load_artifact(self.conn, f"{model_type}_shap_values")
        shap_data = load_artifact(self.conn, f"{model_type}_shap_data")
        return shap_values, shap_data

    def calculate_shap_dynamically(self, model, X: pd.DataFrame, model_type: str = 'tree'):
        """
        在预测时动态计算单个样本或批次的SHAP值
        """
        if not SHAP_AVAILABLE:
            log_message("SHAP is not available. Cannot calculate SHAP.")
            return None, None
            
        try:
            if model_type == 'tree':
                explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.Explainer(model)
                
            shap_values = explainer.shap_values(X)
            return shap_values, explainer.expected_value
        except Exception as e:
            log_message(f"Dynamic SHAP calculation failed: {e}")
            return None, None
