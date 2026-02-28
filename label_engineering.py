"""
标签工程模块 (Label Engineering)
专门处理多级标签生成 (ISTH评分) 和时序预测窗口标签
"""

import pandas as pd
import numpy as np
import warnings
from typing import Dict, Tuple

from utils import log_message

class LabelGenerator:
    """凝血状态标签生成器"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        
    def calculate_isth_score(self, row: pd.Series) -> int:
        """
        计算单时间点的显性DIC ISTH评分
        输入: 包含 platelet, pt, fibrinogen, d_dimer 的宽表行
        输出: 评分 (0-8)
        """
        score = 0
        
        # 1. 血小板计数 (x10^9/L)
        plt = row.get('platelet', np.nan)
        if pd.notna(plt):
            if plt < 50:
                score += 2
            elif plt < 100:
                score += 1
                
        # 2. D-Dimer 或 FDP 升高 (作为凝血激活标志)
        # 假设 d_dimer 正常范围上限通常为0.5 mg/L FEU
        dd = row.get('d_dimer', np.nan)
        if pd.notna(dd):
            if dd > 5.0:  # 强阳性
                score += 3
            elif dd > 0.5:  # 中度阳性
                score += 2
                
        # 3. PT 延长 (秒)
        # 假设标准对照为 12s
        pt = row.get('pt', np.nan)
        if pd.notna(pt):
            prolongation = pt - 12.0
            if prolongation > 6:
                score += 2
            elif prolongation >= 3:
                score += 1
                
        # 4. 纤维蛋白原水平 (g/L)
        fib = row.get('fibrinogen', np.nan)
        if pd.notna(fib):
            if fib < 1.0:
                score += 1
                
        return score
        
    def generate_isth_labels(self, df_wide: pd.DataFrame) -> pd.DataFrame:
        """
        根据宽表数据生成多级凝血分类标签
        返回包含新列 'isth_score' 和 'dic_label' 的数据框
        dic_label: 0 (Normal), 1 (Pre-DIC), 2 (Overt DIC)
        """
        log_message("Generating multi-level ISTH labels...", self.verbose)
        df_labels = df_wide.copy()
        
        # 确保列名匹配：在特征工程中，确保有 'platelet', 'pt', 'fibrinogen', 'd_dimer'
        # 如果列名有别则需要在这里做个映射。假设宽表有这些列。
        
        df_labels['isth_score'] = df_labels.apply(self.calculate_isth_score, axis=1)
        
        # 切分多级标签
        def map_isth_to_label(score):
            if pd.isna(score):
                return np.nan
            if score >= 5:
                # Overt-DIC (显性DIC)
                return 2
            elif score >= 3:
                # Pre-DIC (非显性DIC)
                return 1
            else:
                # Normal (正常)
                return 0
                
        df_labels['dic_label'] = df_labels['isth_score'].apply(map_isth_to_label)
        
        counts = df_labels['dic_label'].value_counts().to_dict()
        log_message(f"ISTH Label distribution: {counts}", self.verbose)
        
        return df_labels

    def generate_hybrid_labels(self, df_wide: pd.DataFrame, scenario: str) -> pd.DataFrame:
        """
        基于场景生成混合规则标签 (ICD + Lab Rules)
        DIC: ISTH 评分 >= 5 (Overt), >= 3 (Pre-DIC)
        TIC: INR > 1.5 AND Fibrinogen < 150 mg/dL
        HELLP: PLT < 100 AND LDH > 600 AND AST > 70
        PPH: Fibrinogen < 200 mg/dL
        VTE: D-dimer > 0.5 mg/L FEU
        """
        log_message(f"Generating hybrid labels for scenario: {scenario}...", self.verbose)
        df_labels = df_wide.copy()
        scenario_upper = scenario.upper()
        
        # 默认使用 DIC/SIC 逻辑 (ISTH 评分) 作为回退
        if 'isth_score' not in df_labels.columns:
            df_labels['isth_score'] = df_labels.apply(self.calculate_isth_score, axis=1)
            
        def map_hybrid_label(row):
            if scenario_upper in ['DIC', 'SIC']:
                score = row.get('isth_score', 0)
                if pd.isna(score): return np.nan
                if score >= 5: return 2      # 显性 DIC
                elif score >= 3: return 1    # Pre-DIC
                else: return 0
                
            elif scenario_upper == 'TIC':
                inr = row.get('PT - INR', row.get('pt - inr', np.nan))
                fib = row.get('fibrinogen', row.get('Fibrinogen', np.nan))
                if pd.isna(inr) or pd.isna(fib): return np.nan
                # INR > 1.5 && Fibrinogen < 150 mg/dL (1.5g/L)
                if inr > 1.5 and fib < 150: return 2
                elif inr > 1.2 and fib < 200: return 1
                else: return 0
                
            elif scenario_upper == 'HELLP':
                plt = row.get('platelets x 1000', row.get('platelet', np.nan))
                ldh = row.get('LDH', row.get('ldh', np.nan))
                ast = row.get('AST', row.get('ast', np.nan))
                if pd.isna(plt) or pd.isna(ldh) or pd.isna(ast): return np.nan
                # 三联征
                if plt < 100 and ldh > 600 and ast > 70: return 2 # 完全 HELLP
                elif (plt < 100) or (ldh > 600 and ast > 70): return 1 # 部分 HELLP
                else: return 0
                
            elif scenario_upper in ['PPH', 'PH']:
                fib = row.get('fibrinogen', row.get('Fibrinogen', np.nan))
                if pd.isna(fib): return np.nan
                if fib < 200: return 2
                elif fib < 300: return 1
                else: return 0
                
            elif scenario_upper == 'VTE':
                dd = row.get('D-dimer', row.get('d_dimer', np.nan))
                if pd.isna(dd): return np.nan
                if dd > 0.5: return 2
                elif dd > 0.25: return 1
                else: return 0
                
            else:
                # 默认返回正常
                return 0
                
        df_labels['dic_label'] = df_labels.apply(map_hybrid_label, axis=1)
        
        counts = df_labels['dic_label'].value_counts().to_dict()
        log_message(f"Hybrid {scenario_upper} Label distribution: {counts}", self.verbose)
        
        return df_labels

    def generate_dynamic_horizons(self, 
                                  df_timeseries: pd.DataFrame, 
                                  patient_id_col: str = 'patientunitstayid',
                                  time_col: str = 'time_hours',
                                  label_col: str = 'dic_label',
                                  horizons_hours: list = [6, 24, 72]) -> pd.DataFrame:
        """
        生成多预测时窗的时序动态标签
        判断当前时刻是否会在未来 H 小时内发生 Overt DIC (dic_label >= 2)
        返回: 新增 'target_Xh' 标签列的 DataFrame
        """
        log_message(f"Generating dynamic time horizons {horizons_hours}h...", self.verbose)
        
        df_labeled = df_timeseries.copy().sort_values([patient_id_col, time_col])
        
        for h in horizons_hours:
            target_col = f'target_{h}h'
            df_labeled[target_col] = 0
            
            # 使用高效的 groupby 向量化计算，或者最坏情况 O(N) 滑动窗口
            for _, group in df_labeled.groupby(patient_id_col):
                # 如果这个病人从没发生DIC，提前跳过
                if (group[label_col] < 2).all():
                    continue
                    
                times = group[time_col].values
                labels = group[label_col].values
                indices = group.index
                
                for i in range(len(times)):
                    current_time = times[i]
                    # 查看未来 h 小时内的所有点
                    future_mask = (times > current_time) & (times <= current_time + h)
                    future_labels = labels[future_mask]
                    
                    if np.any(future_labels >= 2):
                        df_labeled.loc[indices[i], target_col] = 1
                        
        log_message("Dynamic labels generated successfully.", self.verbose)
        return df_labeled
