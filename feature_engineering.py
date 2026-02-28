"""
特征工程模块 - 凝血异常预测模型
包含基础统计特征、动态特征(速度/加速度)、领域知识特征等
"""

import pandas as pd
import numpy as np
from typing import Union, List, Tuple, Optional, Dict
import warnings

from config import (
    FEATURE_CONFIG,
    SOFA_COAGULATION_SCORE,
    SHOCK_INDEX_THRESHOLDS,
    SOFA_COAGULATION_SCORE,
    SHOCK_INDEX_THRESHOLDS,
    COAGULATION_LABS,
    PATIENT_FEATURE_CONFIG,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from utils import (
    safe_divide,
    calculate_relative_change,
    log_message
)

try:
    from advanced_imputation import AdvancedImputer
    ADVANCED_IMPUTER_AVAILABLE = True
except ImportError:
    ADVANCED_IMPUTER_AVAILABLE = False


# tsfresh integration
try:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import MinimalFCParameters, ComprehensiveFCParameters
    TSFRESH_AVAILABLE = True
except ImportError:
    TSFRESH_AVAILABLE = False
    warnings.warn("tsfresh not installed. tsfresh feature extraction will be skipped.")

# Boruta integration
try:
    from boruta import BorutaPy
    from sklearn.ensemble import RandomForestClassifier
    BORUTA_AVAILABLE = True
except ImportError:
    BORUTA_AVAILABLE = False
    warnings.warn("Boruta not installed. Boruta feature selection will be skipped.")

# Feature Selection
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

# VIF
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    warnings.warn("statsmodels not installed. VIF analysis will be skipped.")


class FeatureEngineer:
    """特征工程器"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.feature_names = []
        
    def check_multicollinearity(self, 
                               df: pd.DataFrame, 
                               threshold: float = 3.0,
                               exclude_cols: List[str] = None) -> pd.DataFrame:
        """
        Check for multicollinearity using Variance Inflation Factor (VIF)
        
        Args:
            df: Input DataFrame (feature matrix)
            threshold: VIF threshold for warning (default 3.0, tightened from 10.0 per optimization guidelines)
            exclude_cols: Columns to exclude from check (e.g. IDs)
            
        Returns:
            DataFrame with VIF scores
        """
        if not STATSMODELS_AVAILABLE:
            return pd.DataFrame()
            
        log_message("Checking multicollinearity using VIF...", self.verbose)
        
        # Prepare data
        X = df.copy()
        
        # Exclude non-numeric and ID columns
        if exclude_cols is None:
            exclude_cols = ['patientunitstayid', 'labresultoffset', 'time', 'split_group', 'label']
            
        # Drop excluded cols
        X = X.drop(columns=[c for c in X.columns if c in exclude_cols], errors='ignore')
        
        # Drop non-numeric cols
        X = X.select_dtypes(include=[np.number])
        
        # Drop NaNs (VIF requires no NaNs)
        # We assume imputation is done, but safe check
        if X.isnull().any().any():
            log_message("Warning: NaNs found in features. Filling with mean for VIF check.", self.verbose)
            X = X.fillna(X.mean())
            
        # Handle constants (variance = 0) to avoid Inf VIF
        X = X.loc[:, (X != X.iloc[0]).any()]
        
         # Check constant again after drop
        if X.shape[1] == 0:
             return pd.DataFrame()
        
        try:
            vif_data = pd.DataFrame()
            vif_data["feature"] = X.columns
            
            # Calculate VIF
            # This can be slow for many features. 
            # If > 100 features, maybe warn or sample?
            # For now, we run it.
            
            vif_values = []
            for i in range(len(X.columns)):
                try:
                    val = variance_inflation_factor(X.values, i)
                    vif_values.append(val)
                except Exception:
                    vif_values.append(np.inf)
            
            vif_data["VIF"] = vif_values
            
            # Sort
            vif_data = vif_data.sort_values("VIF", ascending=False)
            
            # Log high VIFs
            high_vif = vif_data[vif_data['VIF'] > threshold]
            if not high_vif.empty:
                log_message(f"Found {len(high_vif)} features with VIF > {threshold}", self.verbose)
                if self.verbose:
                    print(high_vif.head(10))
            
            return vif_data
            
        except Exception as e:
            log_message(f"Error calculating VIF: {e}", self.verbose)
            return pd.DataFrame()

    def select_features_rfe(self,
                           X: pd.DataFrame,
                           y: pd.Series,
                           n_features_to_select: int = None,
                           step: int = 1,
                           use_boruta: bool = True) -> List[str]:
        """
        Select features using Recursive Feature Elimination (RFE) or Boruta
        """
        log_message("Selecting features...", self.verbose)
        
        exclude_cols = ['patientunitstayid', 'labresultoffset', 'time', 'split_group', 'label']
        X_clean = X.drop(columns=[c for c in X.columns if c in exclude_cols], errors='ignore')
        X_clean = X_clean.select_dtypes(include=[np.number])
        X_clean = X_clean.fillna(0)
        
        if use_boruta and BORUTA_AVAILABLE:
            log_message("Running Boruta Feature Selection Algorithm...", self.verbose)
            try:
                rf = RandomForestClassifier(n_jobs=-1, class_weight='balanced', max_depth=5)
                feat_selector = BorutaPy(rf, n_estimators='auto', verbose=0, random_state=42)
                feat_selector.fit(X_clean.values, y.values)
                selected_features = X_clean.columns[feat_selector.support_].tolist()
                log_message(f"Boruta selected {len(selected_features)} features.", self.verbose)
                
                if len(selected_features) > 0:
                    return selected_features
                else:
                    log_message("Boruta selected 0 features, falling back to all features.", self.verbose)
            except Exception as e:
                log_message(f"Boruta failed: {e}. Falling back to RFE...", self.verbose)
                
        # RFE Fallback
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
        try:
            selector = RFE(estimator, n_features_to_select=n_features_to_select, step=step, verbose=0)
            selector = selector.fit(X_clean, y)
            selected_features = X_clean.columns[selector.support_].tolist()
            log_message(f"RFE selected {len(selected_features)} features.", self.verbose)
            return selected_features
        except Exception as e:
            log_message(f"RFE failed: {e}", self.verbose)
            return X_clean.columns.tolist()
    
    def compute_statistical_features(self,
                                    df: pd.DataFrame,
                                    patient_id_column: str = 'patientunitstayid',
                                    time_column: str = 'labresultoffset',
                                    value_column: str = 'labresult',
                                    lab_name_column: str = 'labname',
                                    window_hours: List[int] = None) -> pd.DataFrame:
        """
        计算滑动窗口内的统计特征
        
        特征包括:
        - Min/Max: 极值
        - Mean/Median: 基线水平
        - Std/CV: 波动性
        - Last: 最新值
        
        Args:
            df: 输入数据框
            patient_id_column: 患者ID列名
            time_column: 时间列名(分钟)
            value_column: 数值列名
            lab_name_column: 检测项目列名
            window_hours: 窗口大小列表(小时)
        
        Returns:
            特征数据框
        """
        if window_hours is None:
            window_hours = FEATURE_CONFIG['window_sizes']
        
        log_message(
            f"Computing statistical features for windows: {window_hours}h...",
            self.verbose
        )
        
        all_features = []
        
        # 优化: 若启用了 tsfresh，可替代大部分手写特征生成，这里为了兼容当前架构，保留循环。
        # 此处使用简单的 tsfresh 抽取，或者保留原本的快速计算。为了彻底优化，这里如果可能，调用 tsfresh
        if TSFRESH_AVAILABLE and False: # 设为False以保持滚动窗口的兼容性, 后续可扩展
            pass 
            
        for (patient_id, lab_name), group in df.groupby([patient_id_column, lab_name_column]):
            group = group.sort_values(time_column)
            
            for window_h in window_hours:
                window_minutes = window_h * 60
                
                # 获取当前时间窗口内的数据
                current_time = group[time_column].max()
                window_mask = (group[time_column] >= current_time - window_minutes) & \
                             (group[time_column] <= current_time)
                window_data = group.loc[window_mask, value_column]
                
                if len(window_data) == 0:
                    continue
                
                # 计算统计特征
                features = {
                    patient_id_column: patient_id,
                    'lab_name': lab_name,
                    'time': current_time,
                    f'{lab_name}_min_{window_h}h': window_data.min(),
                    f'{lab_name}_max_{window_h}h': window_data.max(),
                    f'{lab_name}_mean_{window_h}h': window_data.mean(),
                    f'{lab_name}_median_{window_h}h': window_data.median(),
                    f'{lab_name}_std_{window_h}h': window_data.std(),
                    f'{lab_name}_cv_{window_h}h': safe_divide(window_data.std(), window_data.mean()),
                    f'{lab_name}_last': window_data.iloc[-1],
                    f'{lab_name}_count_{window_h}h': len(window_data),
                }
                
                all_features.append(features)
        
        features_df = pd.DataFrame(all_features)
        
        log_message(
            f"Statistical features computed: {features_df.shape}",
            self.verbose
        )
        
        return features_df
        
    def extract_tsfresh_features(self, 
                                 df: pd.DataFrame, 
                                 patient_id_column: str = 'patientunitstayid',
                                 time_column: str = 'labresultoffset',
                                 value_column: str = 'labresult',
                                 lab_name_column: str = 'labname') -> pd.DataFrame:
        """
        使用 tsfresh 提取全量时序特征
        """
        if not TSFRESH_AVAILABLE:
            warnings.warn("tsfresh not available. Skipping tsfresh extraction.")
            return pd.DataFrame()
            
        log_message("Extracting advanced time-series features using tsfresh...", self.verbose)
        
        # Format for tsfresh: id_col, time_col, kind_col, value_col
        # NOTE: For very large datasets, use MinimalFCParameters or extract per chunk to avoid OOM
        try:
            extracted_features = extract_features(
                df,
                column_id=patient_id_column,
                column_sort=time_column,
                column_kind=lab_name_column,
                column_value=value_column,
                default_fc_parameters=MinimalFCParameters(),
                n_jobs=0  # 0 to disable multiprocessing which can stall in certain environments
            )
            # Extracted features index is patient_id
            extracted_features = extracted_features.reset_index().rename(columns={'index': patient_id_column})
            # Drop constant features
            extracted_features = extracted_features.loc[:, (extracted_features != extracted_features.iloc[0]).any()]
            return extracted_features
        except Exception as e:
            warnings.warn(f"tsfresh extraction failed: {e}")
            return pd.DataFrame()
    
    def compute_dynamic_features(self,
                                df: pd.DataFrame,
                                patient_id_column: str = 'patientunitstayid',
                                time_column: str = 'labresultoffset',
                                value_column: str = 'labresult',
                                lab_name_column: str = 'labname',
                                velocity_window_hours: Optional[int] = None,
                                focus_labs: Optional[List[str]] = None) -> pd.DataFrame:
        """
        计算动态特征 - 速度(一阶导数)和加速度(二阶导数)
        
        核心特征:
        - 血小板下降速率: 最强的DIC预测因子
        - 相对变化率: 比绝对值更有预测价值
        
        Args:
            df: 输入数据框
            patient_id_column: 患者ID列名
            time_column: 时间列名(分钟)
            value_column: 数值列名
            lab_name_column: 检测项目列名
            velocity_window_hours: 速度计算窗口(小时)
            focus_labs: 重点计算的检测项目列表
        
        Returns:
            动态特征数据框
        """
        if velocity_window_hours is None:
            velocity_window_hours = FEATURE_CONFIG['velocity_window_hours']
        
        if focus_labs is None:
            focus_labs = FEATURE_CONFIG['critical_dynamic_features']
        
        log_message(
            f"Computing dynamic features (velocity/acceleration) for {len(focus_labs)} critical labs...",
            self.verbose
        )
        
        all_features = []
        
        for (patient_id, lab_name), group in df.groupby([patient_id_column, lab_name_column]):
            # Check if we should use all labs
            use_all_labs = FEATURE_CONFIG.get('lab_selection', {}).get('use_all_labs', False)
            
            # 只计算关键指标的动态特征 (Unless use_all_labs is True)
            if not use_all_labs and not any(lab in lab_name for lab in focus_labs):
                continue
            
            group = group.sort_values(time_column)
            
            if len(group) < 2:
                continue
            
            # 获取当前值和历史值
            current_time = group[time_column].iloc[-1]
            current_value = group[value_column].iloc[-1]
            
            # 计算速度(变化率)
            window_minutes = velocity_window_hours * 60
            past_time = current_time - window_minutes
            
            # 找到最接近past_time的值
            past_mask = group[time_column] <= past_time
            if past_mask.sum() > 0:
                past_value = group.loc[past_mask, value_column].iloc[-1]
                past_time_actual = group.loc[past_mask, time_column].iloc[-1]
                
                # 计算绝对变化率和相对变化率
                time_diff_hours = (current_time - past_time_actual) / 60
                absolute_velocity = safe_divide(
                    current_value - past_value,
                    time_diff_hours
                )
                relative_velocity = calculate_relative_change(
                    current_value, past_value, as_percentage=True
                )
                
                # 计算加速度(速度的变化)
                # 需要至少3个点
                if len(group) >= 3:
                    mid_time = current_time - window_minutes / 2
                    mid_mask = group[time_column] <= mid_time
                    if mid_mask.sum() > 0:
                        mid_value = group.loc[mid_mask, value_column].iloc[-1]
                        mid_time_actual = group.loc[mid_mask, time_column].iloc[-1]
                        
                        # 前半段速度
                        velocity_1 = safe_divide(
                            mid_value - past_value,
                            (mid_time_actual - past_time_actual) / 60
                        )
                        # 后半段速度
                        velocity_2 = safe_divide(
                            current_value - mid_value,
                            (current_time - mid_time_actual) / 60
                        )
                        # 加速度
                        acceleration = safe_divide(
                            velocity_2 - velocity_1,
                            time_diff_hours / 2
                        )
                    else:
                        acceleration = np.nan
                else:
                    acceleration = np.nan
                
                features = {
                    patient_id_column: patient_id,
                    'lab_name': lab_name,
                    'time': current_time,
                    f'{lab_name}_velocity_abs_{velocity_window_hours}h': absolute_velocity,
                    f'{lab_name}_velocity_rel_{velocity_window_hours}h': relative_velocity,
                    f'{lab_name}_acceleration_{velocity_window_hours}h': acceleration,
                    f'{lab_name}_is_declining': 1 if relative_velocity < 0 else 0,
                    f'{lab_name}_rapid_decline': 1 if relative_velocity < -30 else 0,  # 下降>30%
                }
                
                all_features.append(features)
        
        features_df = pd.DataFrame(all_features)
        
        log_message(
            f"Dynamic features computed: {features_df.shape}",
            self.verbose
        )
        
        return features_df
    
    def compute_sofa_coagulation_score(self,
                                      platelet_count: Union[float, pd.Series]) -> Union[int, pd.Series]:
        """
        计算SOFA评分的凝血分量
        
        Args:
            platelet_count: 血小板计数 (x 10³/μL)
        
        Returns:
            SOFA凝血评分 (0-4)
        """
        def _score_single(plt):
            if pd.isna(plt):
                return np.nan
            
            for min_val, max_val, score in SOFA_COAGULATION_SCORE['thresholds']:
                if min_val <= plt < max_val:
                    return score
            return 0
        
        if isinstance(platelet_count, pd.Series):
            return platelet_count.apply(_score_single)
        else:
            return _score_single(platelet_count)
    
    def compute_shock_index(self,
                           heart_rate: Union[float, pd.Series],
                           systolic_bp: Union[float, pd.Series]) -> Union[float, pd.Series]:
        """
        计算休克指数(Shock Index)
        
        SI = 心率 / 收缩压
        
        Args:
            heart_rate: 心率 (bpm)
            systolic_bp: 收缩压 (mmHg)
        
        Returns:
            休克指数
        """
        return safe_divide(heart_rate, systolic_bp)
    
    def compute_nlr(self,
                   neutrophils: Union[float, pd.Series],
                   lymphocytes: Union[float, pd.Series]) -> Union[float, pd.Series]:
        """
        计算中性粒细胞/淋巴细胞比值(NLR)
        
        Args:
            neutrophils: 中性粒细胞计数
            lymphocytes: 淋巴细胞计数
        
        Returns:
            NLR
        """
        return safe_divide(neutrophils, lymphocytes)
    
    def compute_plr(self,
                   platelets: Union[float, pd.Series],
                   lymphocytes: Union[float, pd.Series]) -> Union[float, pd.Series]:
        """
        计算血小板/淋巴细胞比值(PLR)
        
        Args:
            platelets: 血小板计数
            lymphocytes: 淋巴细胞计数
        
        Returns:
            PLR
        """
        return safe_divide(platelets, lymphocytes)
    
    def compute_domain_knowledge_features(self,
                                         df: pd.DataFrame,
                                         patient_id_column: str = 'patientunitstayid') -> pd.DataFrame:
        """
        计算领域知识特征
        
        包括:
        - SOFA凝血评分
        - 休克指数
        - NLR, PLR等炎症标志物
        
        Args:
            df: 包含各种临床指标的宽表
            patient_id_column: 患者ID列名
        
        Returns:
            领域知识特征数据框
        """
        log_message("Computing domain knowledge features...", self.verbose)
        
        df_features = df.copy()
        
        # SOFA凝血评分
        if 'platelets x 1000' in df.columns:
            df_features['SOFA_coag_score'] = self.compute_sofa_coagulation_score(
                df['platelets x 1000']
            )
            
            # ΔSOFA (if available) - requires time sorting and shift.
            # Simplified version: difference within the same patient
            if 'time' in df_features.columns:
                df_features = df_features.sort_values([patient_id_column, 'time'])
                df_features['SOFA_coag_diff_6h'] = df_features.groupby(patient_id_column)['SOFA_coag_score'].diff()
                df_features['SOFA_coag_diff_6h'] = df_features['SOFA_coag_diff_6h'].fillna(0)
        
        # 休克指数
        if 'heart rate' in df.columns and 'systolic BP' in df.columns:
            df_features['shock_index'] = self.compute_shock_index(
                df['heart rate'], df['systolic BP']
            )
            
            # 休克指数分类
            df_features['shock_index_category'] = pd.cut(
                df_features['shock_index'],
                bins=[0, 0.7, 1.0, float('inf')],
                labels=['normal', 'at_risk', 'shock']
            )
        
        # NLR
        if 'neutrophils' in df.columns and 'lymphocytes' in df.columns:
            df_features['NLR'] = self.compute_nlr(
                df['neutrophils'], df['lymphocytes']
            )
        
        # PLR
        if 'platelets x 1000' in df.columns and 'lymphocytes' in df.columns:
            df_features['PLR'] = self.compute_plr(
                df['platelets x 1000'], df['lymphocytes']
            )
        
        # SIRS评分组件(简化版)
        sirs_components = 0
        if 'temperature' in df.columns:
            df_features['temp_abnormal'] = ((df['temperature'] < 36) | (df['temperature'] > 38)).astype(int)
            sirs_components += df_features['temp_abnormal']
        
        if 'heart rate' in df.columns:
            df_features['hr_abnormal'] = (df['heart rate'] > 90).astype(int)
            sirs_components += df_features['hr_abnormal']
        
        if 'respiratory rate' in df.columns:
            df_features['rr_abnormal'] = (df['respiratory rate'] > 20).astype(int)
            sirs_components += df_features['rr_abnormal']
        
        if 'WBC' in df.columns:
            df_features['wbc_abnormal'] = ((df['WBC'] < 4) | (df['WBC'] > 12)).astype(int)
            sirs_components += df_features['wbc_abnormal']
        
        if isinstance(sirs_components, pd.Series):
            df_features['SIRS_score'] = sirs_components
        
        log_message(
            f"Domain knowledge features computed: {df_features.shape}",
            self.verbose
        )
        
        return df_features
    
    def compute_interaction_features(self,
                                    df: pd.DataFrame) -> pd.DataFrame:
        """
        计算交互特征
        
        包括:
        - 凝血三联征 (血小板 × PT × 纤维蛋白原)
        - 肝功能 × 凝血功能
        
        Args:
            df: 输入数据框
        
        Returns:
            包含交互特征的数据框
        """
        log_message("Computing interaction features...", self.verbose)
        
        df_features = df.copy()
        
        # 凝血三联征指标
        required_cols = ['platelets x 1000', 'PT - INR', 'fibrinogen']
        if all(col in df.columns for col in required_cols):
            # 凝血功能综合指数(越高越差)
            df_features['coag_composite_risk'] = (
                safe_divide(1, df['platelets x 1000']) *  # 血小板越低越差
                df['PT - INR'] *  # INR越高越差
                safe_divide(1, df['fibrinogen'])  # 纤维蛋白原越低越差
            )
        
        # HELLP综合征特征组合
        required_cols = ['LDH', 'AST', 'platelets x 1000']
        if all(col in df.columns for col in required_cols):
            df_features['HELLP_risk_score'] = (
                safe_divide(df['LDH'], 200) +  # LDH升高
                safe_divide(df['AST'], 40) +  # AST升高
                safe_divide(150, df['platelets x 1000'])  # 血小板降低
            )
        
        # 肝肾功能与凝血的交互
        required_cols = ['ALT', 'PT - INR']
        if all(col in df.columns for col in required_cols):
            df_features['liver_coag_interaction'] = df['ALT'] * df['PT - INR']

        
        log_message(
            f"Interaction features computed: {df_features.shape}",
            self.verbose
        )
        
        return df_features
    
    def pivot_lab_data_to_wide(self,
                              df: pd.DataFrame,
                              patient_id_column: str = 'patientunitstayid',
                              time_column: str = 'labresultoffset',
                              value_column: str = 'labresult',
                              lab_name_column: str = 'labname') -> pd.DataFrame:
        """
        将长表格式的实验室数据转换为宽表格式
        
        Args:
            df: 长表格式数据框
            patient_id_column: 患者ID列名
            time_column: 时间列名
            value_column: 数值列名
            lab_name_column: 检测项目列名
        
        Returns:
            宽表格式数据框
        """
        log_message("Pivoting lab data to wide format...", self.verbose)
        
        # 数据透视
        df_wide = df.pivot_table(
            index=[patient_id_column, time_column],
            columns=lab_name_column,
            values=value_column,
            aggfunc='mean'  # 如果有重复,取均值
        ).reset_index()
        
        log_message(
            f"Wide format data: {df_wide.shape}",
            self.verbose
        )
        
        return df_wide
    
    def create_feature_matrix(self,
                             df: pd.DataFrame,
                             patient_id_column: str = 'patientunitstayid',
                             time_column: str = 'labresultoffset',
                             value_column: str = 'labresult',
                             lab_name_column: str = 'labname',
                             include_dynamic: bool = True,
                             include_domain: bool = True,
                             include_interaction: bool = True) -> pd.DataFrame:
        """
        创建完整的特征矩阵
        
        流程:
        1. 计算统计特征
        2. 计算动态特征
        3. 转换为宽表
        4. 计算领域知识特征
        5. 计算交互特征
        
        Args:
            df: 输入数据框(长表格式)
            patient_id_column: 患者ID列名
            time_column: 时间列名
            value_column: 数值列名
            lab_name_column: 检测项目列名
            include_dynamic: 是否包含动态特征
            include_domain: 是否包含领域知识特征
            include_interaction: 是否包含交互特征
        
        Returns:
            特征矩阵
        """
        log_message("="*60, self.verbose)
        log_message("Creating feature matrix...", self.verbose)
        log_message("="*60, self.verbose)
        
        # 1. 统计特征
        stat_features = self.compute_statistical_features(
            df, patient_id_column, time_column, value_column, lab_name_column
        )
        
        # 2. 动态特征
        if include_dynamic:
            dynamic_features = self.compute_dynamic_features(
                df, patient_id_column, time_column, value_column, lab_name_column
            )
            # 合并动态特征
            if not dynamic_features.empty:
                stat_features = pd.merge(
                    stat_features, dynamic_features,
                    on=[patient_id_column, 'lab_name', 'time'],
                    how='outer'
                )
        
        # 3. 转换为宽表
        df_wide = self.pivot_lab_data_to_wide(
            df, patient_id_column, time_column, value_column, lab_name_column
        )
        
        # Merge Statistical & Dynamic Features
        if not stat_features.empty:
            # stat_features is in 'long' format (one row per lab calculation)
            # Need to flatten to wide (one row per patient/time)
            
            # 1. Rename 'time' to match time_column
            temp_stats = stat_features.copy()
            if 'time' in temp_stats.columns and time_column != 'time':
                temp_stats.rename(columns={'time': time_column}, inplace=True)
            
            # 2. Drop non-feature columns (except keys)
            if 'lab_name' in temp_stats.columns:
                temp_stats.drop(columns=['lab_name'], inplace=True)
            
            # 3. Aggregate to single row per patient/time
            # Since feature columns are disjoint (e.g. platelet_min vs inr_min), we can use 'first' or 'max'
            stats_wide = temp_stats.groupby([patient_id_column, time_column]).first().reset_index()
            
            # 4. Merge with df_wide
            # Use left join to keep all rows from df_wide (which has the grid)
            df_wide = pd.merge(
                df_wide,
                stats_wide,
                on=[patient_id_column, time_column],
                how='left'
            )
            
        # 3.5 提取核心高度缺失变量的缺失指示符与使用 MissForest 填补
        if ADVANCED_IMPUTER_AVAILABLE:
            log_message("Applying Advanced Imputation (MissForest) on wide feature matrix...", self.verbose)
            adv_imputer = AdvancedImputer(self.verbose)
            
            # Explicit missing indicator for d_dimer (if it exists in the cohort)
            for col in df_wide.columns:
                if 'd_dimer' in col.lower() or 'ddimer' in col.lower() or 'd-dimer' in col.lower():
                    indicator_col = f'{col}_is_missing'
                    df_wide[indicator_col] = df_wide[col].isna().astype(int)
                    log_message(f"Created explicit missing indicator for {col}", self.verbose)
            
            # Use MissForest for highly missing features in the wide format
            # We skip non-numeric and ID columns
            impute_cols = [c for c in df_wide.columns if c not in [patient_id_column, time_column] and pd.api.types.is_numeric_dtype(df_wide[c])]
            
            # Impute
            try:
                df_wide = adv_imputer.impute_missforest(df_wide, impute_cols, max_iter=3)
            except Exception as e:
                log_message(f"MissForest wide imputation failed: {e}. Passing.", self.verbose)
                
        # 4. 领域知识特征
        if include_domain:
            df_wide = self.compute_domain_knowledge_features(df_wide, patient_id_column)
        
        # 5. 交互特征
        if include_interaction:
            df_wide = self.compute_interaction_features(df_wide)
        
        log_message("="*60, self.verbose)
        log_message(f"Feature matrix created: {df_wide.shape}", self.verbose)
        log_message("="*60, self.verbose)
        
        
        return df_wide

    def process_demographics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        处理人口统计学特征
        
        Args:
            df: 患者信息数据框
        
        Returns:
            处理后的特征数据框
        """
        log_message("Processing demographic features...", self.verbose)
        
        # 只保留需要的列
        cols = PATIENT_FEATURE_CONFIG['demographics'] + ['patientunitstayid']
        # 确保列存在
        available_cols = [c for c in cols if c in df.columns]
        df_demo = df[available_cols].copy()
        
        # 1. 处理年龄
        if 'age' in df_demo.columns:
            # 处理 '> 89'
            df_demo['age'] = df_demo['age'].replace('> 89', PATIENT_FEATURE_CONFIG['age_processing']['replace_gt_89'])
            # 转为数值, 无法转换的(空值)设为NaN
            df_demo['age'] = pd.to_numeric(df_demo['age'], errors='coerce')
            
        # 2. 处理性别 (Label Encoding: Female=0, Male=1, Other=NaN/2)
        if 'gender' in df_demo.columns:
            le = LabelEncoder()
            # 填充缺失值为'Unknown'以避免报错
            gender_filled = df_demo['gender'].fillna('Unknown')
            df_demo['gender_encoded'] = le.fit_transform(gender_filled.astype(str))
            # Drop original categorical column
            df_demo.drop(columns=['gender'], inplace=True)
            
        # 3. 处理身高体重
        for col in ['admissionheight', 'admissionweight']:
            if col in df_demo.columns:
                df_demo[col] = pd.to_numeric(df_demo[col], errors='coerce')
                
        return df_demo

    def process_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        处理非结构化文本特征 (apacheadmissiondx)
        
        Args:
            df: 患者信息数据框
            
        Returns:
            TF-IDF特征数据框
        """
        text_cols = PATIENT_FEATURE_CONFIG['text_features']
        # 假设只处理 apacheadmissiondx
        col_name = 'apacheadmissiondx'
        
        if col_name not in df.columns or col_name not in text_cols:
            return pd.DataFrame()
            
        log_message(f"Processing text features for {col_name}...", self.verbose)
        
        # 填充缺失值
        text_data = df[col_name].fillna('').astype(str)
        
        # TF-IDF
        use_config = PATIENT_FEATURE_CONFIG.get('text_processing', {})
        vectorizer = TfidfVectorizer(
            max_features=use_config.get('max_features', 50),
            stop_words=use_config.get('stop_words', 'english'),
            ngram_range=use_config.get('ngram_range', (1, 1))
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform(text_data)
            
            # Get feature names from vectorizer and sanitize them for column names
            feature_names = vectorizer.get_feature_names_out()
            # Clean feature names: remove special chars, replace spaces with underscores, prefix with tfidf_
            clean_feature_names = [f"tfidf_{name.replace(' ', '_').replace('-', '_')}" for name in feature_names]
            
            # 创建DataFrame
            tfidf_df = pd.DataFrame(
                tfidf_matrix.toarray(),
                columns=clean_feature_names,
                index=df.index
            )
            
            # 添加patientunitstayid用于合并
            if 'patientunitstayid' in df.columns:
                tfidf_df['patientunitstayid'] = df['patientunitstayid'].values
                
            return tfidf_df
            
        except Exception as e:
            log_message(f"Error processing text features: {e}", self.verbose)
            return pd.DataFrame()

    def create_patient_features(self, patient_df: pd.DataFrame) -> pd.DataFrame:
        """
        创建患者维度的综合特征 (人口学 + 文本)
        
        Args:
            patient_df: 患者表
            
        Returns:
            合并后的特征表
        """
        # 1. 人口学特征
        demo_df = self.process_demographics(patient_df)
        
        # 2. 文本特征
        text_df = self.process_text_features(patient_df)
        
        # 合并
        if not text_df.empty and 'patientunitstayid' in text_df.columns:
            final_df = pd.merge(demo_df, text_df, on='patientunitstayid', how='left')
        else:
            final_df = demo_df
            
        return final_df


# ========== 便捷函数 ==========

def create_features(lab_df: pd.DataFrame, 
                    verbose: bool = True,
                    patient_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    创建特征的便捷函数
    
    Args:
        lab_df: 实验室数据框(长表格式)
        verbose: 是否打印详细信息
        patient_df: 患者信息数据框 (可选)
    
    Returns:
        特征矩阵
    """
    engineer = FeatureEngineer(verbose=verbose)
    features = engineer.create_feature_matrix(lab_df)
    
    if patient_df is not None:
        patient_features = engineer.create_patient_features(patient_df)
        if not patient_features.empty and 'patientunitstayid' in features.columns:
            features = pd.merge(features, patient_features, on='patientunitstayid', how='left')
            
    return features
