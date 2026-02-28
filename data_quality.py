"""
数据质量报告模块 (Data Quality Report)
用于自动评估数据质量、缺失机制、时序一致性和插值分布偏移
"""

import pandas as pd
import numpy as np
import warnings
from typing import Dict, Any, List, Optional
from scipy.stats import ks_2samp

from config import PHYSIOLOGICAL_RANGES
from utils import log_message, is_within_range

class DataQualityReporter:
    """自动化数据质量报告生成器"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        
    def generate_missing_rate_matrix(self, 
                                     df: pd.DataFrame, 
                                     value_column: str = 'labresult',
                                     lab_name_column: str = 'labname') -> pd.DataFrame:
        """
        计算各特征的缺失率矩阵
        """
        log_message("Generating missing rate matrix...", self.verbose)
        missing_rates = df.groupby(lab_name_column)[value_column].apply(
            lambda x: x.isnull().sum() / len(x)
        ).reset_index(name='missing_rate')
        
        missing_rates = missing_rates.sort_values(by='missing_rate', ascending=False)
        return missing_rates

    def check_temporal_continuity(self, 
                                  df: pd.DataFrame, 
                                  patient_id_column: str = 'patientunitstayid',
                                  time_column: str = 'labresultoffset',
                                  value_column: str = 'labresult',
                                  lab_name_column: str = 'labname',
                                  z_threshold: float = 5.0) -> pd.DataFrame:
        """
        时序连续性检验: 检测测量值突变 (z-score > threshold 的瞬时跳变)
        """
        log_message("Checking temporal continuity (jump detection)...", self.verbose)
        
        jumps_list = []
        for (patient_id, lab_name), group in df.groupby([patient_id_column, lab_name_column]):
            group = group.sort_values(time_column).dropna(subset=[value_column])
            if len(group) < 2:
                continue
            
            values = group[value_column].values
            diffs = np.diff(values)
            if len(diffs) == 0:
                continue
                
            std_diff = np.std(diffs)
            if std_diff == 0:
                continue
                
            z_scores = np.abs(diffs) / std_diff
            jump_indices = np.where(z_scores > z_threshold)[0]
            
            for idx in jump_indices:
                jumps_list.append({
                    patient_id_column: patient_id,
                    lab_name_column: lab_name,
                    'time_before': group.iloc[idx][time_column],
                    'time_after': group.iloc[idx + 1][time_column],
                    'val_before': values[idx],
                    'val_after': values[idx + 1],
                    'z_score': z_scores[idx]
                })
                
        return pd.DataFrame(jumps_list)

    def check_physiological_plausibility(self, 
                                         df: pd.DataFrame, 
                                         value_column: str = 'labresult',
                                         lab_name_column: str = 'labname') -> pd.DataFrame:
        """
        Lab 值生理合理性范围校验
        """
        log_message("Checking physiological plausibility...", self.verbose)
        
        invalid_records = []
        for lab_name, (min_val, max_val) in PHYSIOLOGICAL_RANGES.items():
            mask = df[lab_name_column].str.contains(lab_name, case=False, na=False, regex=False)
            if mask.sum() > 0:
                values = df.loc[mask, value_column]
                outliers = ~is_within_range(values, min_val, max_val) & values.notna()
                outlier_count = outliers.sum()
                if outlier_count > 0:
                    invalid_records.append({
                        lab_name_column: lab_name,
                        'invalid_count': outlier_count,
                        'total_count': mask.sum(),
                        'min_allowed': min_val,
                        'max_allowed': max_val
                    })
                    
        return pd.DataFrame(invalid_records)

    def evaluate_imputation_shift(self, 
                                  df_original: pd.DataFrame, 
                                  df_imputed: pd.DataFrame,
                                  value_column: str = 'labresult',
                                  lab_name_column: str = 'labname') -> pd.DataFrame:
        """
        插补前后分布对比图 (KS-test)
        量化插补引入的分布偏移
        """
        log_message("Evaluating imputation distribution shift (KS-test)...", self.verbose)
        
        results = []
        for lab_name in df_original[lab_name_column].unique():
            orig_vals = df_original.loc[df_original[lab_name_column] == lab_name, value_column].dropna()
            imp_vals = df_imputed.loc[df_imputed[lab_name_column] == lab_name, value_column].dropna()
            
            if len(orig_vals) == 0 or len(imp_vals) == 0:
                continue
                
            stat, p_value = ks_2samp(orig_vals, imp_vals)
            
            results.append({
                lab_name_column: lab_name,
                'ks_statistic': stat,
                'p_value': p_value,
                'shift_detected': p_value < 0.05
            })
            
        return pd.DataFrame(results)

    def generate_full_report(self, 
                             df_raw: pd.DataFrame,
                             df_imputed: Optional[pd.DataFrame] = None,
                             patient_id_column: str = 'patientunitstayid',
                             time_column: str = 'labresultoffset',
                             value_column: str = 'labresult',
                             lab_name_column: str = 'labname') -> Dict[str, pd.DataFrame]:
        """
        生成完整的自动化数据质量报告
        """
        report = {}
        
        report['missing_rates'] = self.generate_missing_rate_matrix(df_raw, value_column, lab_name_column)
        report['temporal_jumps'] = self.check_temporal_continuity(df_raw, patient_id_column, time_column, value_column, lab_name_column)
        report['physiological_invalid'] = self.check_physiological_plausibility(df_raw, value_column, lab_name_column)
        
        if df_imputed is not None:
            report['imputation_shift'] = self.evaluate_imputation_shift(df_raw, df_imputed, value_column, lab_name_column)
            
        return report
