"""
辅助工具函数
"""

import pandas as pd
import numpy as np
from typing import Union, List, Tuple, Optional
import os
from datetime import datetime


def ensure_dir(directory: str) -> None:
    """确保目录存在,不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")


def time_to_hours(time_value: Union[int, float, pd.Timedelta]) -> float:
    """
    将时间转换为小时
    
    Args:
        time_value: 时间值(可以是分钟、pd.Timedelta等)
    
    Returns:
        小时数
    """
    if isinstance(time_value, pd.Timedelta):
        return time_value.total_seconds() / 3600
    elif isinstance(time_value, (int, float)):
        return float(time_value) / 60  # 假设输入是分钟
    else:
        raise ValueError(f"Unsupported time type: {type(time_value)}")


def safe_divide(numerator: Union[float, np.ndarray, pd.Series], 
                denominator: Union[float, np.ndarray, pd.Series], 
                fill_value: float = 0.0) -> Union[float, np.ndarray, pd.Series]:
    """
    安全除法,避免除零错误
    
    Args:
        numerator: 分子
        denominator: 分母
        fill_value: 当分母为0时的填充值
    
    Returns:
        除法结果
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.divide(numerator, denominator)
        
        # Handle pandas Series
        if isinstance(result, pd.Series):
            result = result.replace([np.inf, -np.inf], fill_value)
            result = result.fillna(fill_value)
        # Handle numpy arrays
        elif isinstance(result, np.ndarray):
            result[~np.isfinite(result)] = fill_value
        # Handle scalar values
        elif not np.isfinite(result):
            result = fill_value
            
    return result


def calculate_relative_change(current: Union[float, np.ndarray],
                              previous: Union[float, np.ndarray],
                              as_percentage: bool = True) -> Union[float, np.ndarray]:
    """
    计算相对变化率
    
    Args:
        current: 当前值
        previous: 之前的值
        as_percentage: 是否返回百分比形式
    
    Returns:
        相对变化率
    """
    change = safe_divide(current - previous, previous)
    if as_percentage:
        change = change * 100
    return change


def clip_to_range(value: Union[float, np.ndarray, pd.Series],
                  min_val: float,
                  max_val: float) -> Union[float, np.ndarray, pd.Series]:
    """
    将值裁剪到指定范围
    
    Args:
        value: 输入值
        min_val: 最小值
        max_val: 最大值
    
    Returns:
        裁剪后的值
    """
    if isinstance(value, pd.Series):
        return value.clip(lower=min_val, upper=max_val)
    else:
        return np.clip(value, min_val, max_val)


def is_within_range(value: Union[float, np.ndarray, pd.Series],
                   min_val: float,
                   max_val: float) -> Union[bool, np.ndarray, pd.Series]:
    """
    检查值是否在指定范围内
    
    Args:
        value: 输入值
        min_val: 最小值
        max_val: 最大值
    
    Returns:
        布尔值或布尔数组
    """
    return (value >= min_val) & (value <= max_val)


def get_unique_patient_ids(df: pd.DataFrame, id_column: str = 'patientunitstayid') -> List[int]:
    """
    获取唯一的患者ID列表
    
    Args:
        df: 数据框
        id_column: ID列名
    
    Returns:
        唯一ID列表
    """
    return df[id_column].unique().tolist()


def split_data_by_ratio(df: pd.DataFrame,
                       train_ratio: float = 0.7,
                       val_ratio: float = 0.15,
                       random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    按比例分割数据为训练集、验证集和测试集
    
    Args:
        df: 输入数据框
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        random_state: 随机种子
    
    Returns:
        (训练集, 验证集, 测试集)
    """
    from sklearn.model_selection import train_test_split
    
    test_ratio = 1 - train_ratio - val_ratio
    assert test_ratio > 0, "Invalid split ratios"
    
    # 先分出训练集
    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_ratio), random_state=random_state, shuffle=True
    )
    
    # 再从剩余数据中分出验证集和测试集
    val_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_size), random_state=random_state, shuffle=True
    )
    
    return train_df, val_df, test_df


def print_data_summary(df: pd.DataFrame, name: str = "Dataset") -> None:
    """
    打印数据集摘要信息
    
    Args:
        df: 数据框
        name: 数据集名称
    """
    print(f"\n{'='*50}")
    print(f"{name} Summary")
    print(f"{'='*50}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing': missing,
        'Percentage': missing_pct
    })
    print(missing_df[missing_df['Missing'] > 0].sort_values('Missing', ascending=False))
    print(f"\nData types:")
    print(df.dtypes.value_counts())
    print(f"{'='*50}\n")


def standardize_lab_name(lab_name: str) -> str:
    """
    标准化实验室检测名称
    
    Args:
        lab_name: 原始实验室检测名称
    
    Returns:
        标准化后的名称
    """
    # 移除前后空格,转为小写
    lab_name = lab_name.strip().lower()
    
    # 常见的标准化映射
    mappings = {
        'plt': 'platelets x 1000',
        'platelet': 'platelets x 1000',
        'platelet count': 'platelets x 1000',
        'hemoglobin': 'Hgb',
        'hematocrit': 'Hct',
        'inr': 'PT - INR',
        'prothrombin time': 'PT',
        'aptt': 'PTT',
        'activated partial thromboplastin time': 'PTT',
    }
    
    return mappings.get(lab_name, lab_name)


def calculate_time_decay_weight(time_diff_hours: Union[float, np.ndarray],
                                decay_period_hours: float = 24) -> Union[float, np.ndarray]:
    """
    计算基于时间的衰减权重(指数衰减)
    
    Args:
        time_diff_hours: 时间差(小时)
        decay_period_hours: 衰减周期(小时)
    
    Returns:
        权重值 (0到1之间)
    """
    return np.exp(-time_diff_hours / decay_period_hours)


def aggregate_by_worst_value(values: pd.Series, variable_name: str) -> float:
    """
    根据临床意义选择"最差"值
    
    对于某些指标,最高值最差(如乳酸、INR)
    对于某些指标,最低值最差(如血小板、血红蛋白)
    
    Args:
        values: 数值系列
        variable_name: 变量名
    
    Returns:
        最差值
    """
    if values.empty or values.isnull().all():
        return np.nan
    
    # 定义"值越低越差"的指标
    lower_is_worse = [
        'platelets', 'Hgb', 'Hct', 'RBC',
        'fibrinogen', 'systolic BP', 'diastolic BP', 'SpO2'
    ]
    
    # 定义"值越高越差"的指标
    higher_is_worse = [
        'PT', 'PTT', 'PT - INR', 'D-dimer',
        'lactate', 'LDH', 'ALT', 'AST', 'bilirubin',
        'troponin', 'BNP', 'heart rate', 'respiratory rate'
    ]
    
    var_lower = variable_name.lower()
    
    if any(indicator in var_lower for indicator in lower_is_worse):
        return values.min()
    elif any(indicator in var_lower for indicator in higher_is_worse):
        return values.max()
    else:
        # 默认返回均值
        return values.mean()


def save_dataframe_to_excel_chunks(df: pd.DataFrame,
                                   prefix: str,
                                   max_rows_per_file: int = 1048576) -> None:
    """
    将大数据框分块保存为多个Excel文件
    (Excel单个sheet最大行数限制为1048576)
    
    Args:
        df: 数据框
        prefix: 文件名前缀
        max_rows_per_file: 每个文件最大行数
    """
    total_rows = len(df)
    num_files = int(np.ceil(total_rows / max_rows_per_file))
    
    for i in range(num_files):
        start_idx = i * max_rows_per_file
        end_idx = min((i + 1) * max_rows_per_file, total_rows)
        chunk_df = df.iloc[start_idx:end_idx]
        
        filename = f"{prefix}_{i}.xlsx" if num_files > 1 else f"{prefix}.xlsx"
        chunk_df.to_excel(filename, index=False)
        print(f"Saved {filename} with {len(chunk_df)} rows")


def log_message(message: str, verbose: bool = True) -> None:
    """
    打印带时间戳的日志消息，并记录到文件
    
    Args:
        message: 消息内容
        verbose: 是否打印
    """
    if verbose:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_message = f"[{timestamp}] {message}"
        print(formatted_message)
        
        # 将日志保存到文件以供Dashboard读取
        log_dir = "output/reports"
        try:
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "training_log.txt"), "a", encoding="utf-8") as f:
                f.write(formatted_message + "\n")
        except Exception:
            pass  # 忽略文件写入错误，避免中断程序
