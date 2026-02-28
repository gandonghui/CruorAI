"""
模型评估模块 - 凝血异常预测模型
包含评估指标计算、SHAP可解释性分析、可视化等
"""

import pandas as pd
import numpy as np
from typing import Union, List, Tuple, Optional, Dict, Any
import warnings
import os

# 评估指标
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, classification_report,
    f1_score, precision_score, recall_score,
    brier_score_loss
)
from sklearn.calibration import calibration_curve

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns

# SHAP可解释性
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not installed. Install with: pip install shap")

# 生存分析 (Time-to-Event)
try:
    from lifelines.utils import concordance_index
    LIFELINES_AVAILABLE = True
except ImportError:
    LIFELINES_AVAILABLE = False
    warnings.warn("lifelines not installed. Time-to-event evaluation will be skipped.")

from config import EVALUATION_CONFIG, FILE_PATHS
from utils import log_message, ensure_dir


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.results = {}
    
    def evaluate_binary_classification(self,
                                      y_true: np.ndarray,
                                      y_pred_proba: np.ndarray,
                                      y_pred: Optional[np.ndarray] = None,
                                      threshold: float = 0.5) -> Dict[str, float]:
        """
        评估二分类模型
        
        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            y_pred: 预测标签(可选)
            threshold: 分类阈值
        
        Returns:
            评估指标字典
        """
        log_message("Evaluating binary classification model...", self.verbose)
        
        # 如果没有提供预测标签,根据概率和阈值生成
        if y_pred is None:
            y_pred = (y_pred_proba >= threshold).astype(int)
        
        # 计算指标
        # Handle cases where y_true has only one class (metrics won't work)
        try:
            auroc = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            log_message("Warning: AUROC cannot be computed (only one class in y_true)", self.verbose)
            auroc = 0.0
            
        try:
            auprc = average_precision_score(y_true, y_pred_proba)
        except ValueError:
            log_message("Warning: AUPRC cannot be computed (only one class in y_true)", self.verbose)
            auprc = 0.0
            
        try:
            f1 = f1_score(y_true, y_pred, zero_division=0)
        except ValueError:
            f1 = 0.0
            
        try:
            precision = precision_score(y_true, y_pred, zero_division=0)
        except ValueError:
            precision = 0.0
            
        try:
            recall = recall_score(y_true, y_pred, zero_division=0)
        except ValueError:
            recall = 0.0
            
        try:
            brier = brier_score_loss(y_true, y_pred_proba)
        except ValueError:
            brier = 0.0
        
        results = {
            'auroc': auroc,
            'auprc': auprc,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'recall': recall,
            'specificity': 0.0, # Placeholder, updated below
            'brier_score': brier,
            'threshold': threshold
        }

        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        
        # Handle edge cases where confusion matrix might not be 2x2
        # This can happen when test set has only one class or predictions are all same class
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        elif cm.shape == (1, 1):
            # Only one class present in both y_true and y_pred
            # Check which class is actually present
            unique_classes = np.unique(y_true)
            if len(unique_classes) == 1:
                if unique_classes[0] == 0:  # All negatives
                    tn, fp, fn, tp = int(cm[0, 0]), 0, 0, 0
                else:  # All positives
                    tn, fp, fn, tp = 0, 0, 0, int(cm[0, 0])
            else:
                # Should not happen but handle it
                tn, fp, fn, tp = int(cm[0, 0]), 0, 0, 0
        else:
            # Partial confusion matrix - handle various cases
            log_message(f"Warning: Unusual confusion matrix shape {cm.shape}. "
                       f"Using zeros for missing values.", self.verbose)
            tn = int(cm[0, 0]) if cm.shape[0] > 0 and cm.shape[1] > 0 else 0
            fp = int(cm[0, 1]) if cm.shape[0] > 0 and cm.shape[1] > 1 else 0
            fn = int(cm[1, 0]) if cm.shape[0] > 1 and cm.shape[1] > 0 else 0
            tp = int(cm[1, 1]) if cm.shape[0] > 1 and cm.shape[1] > 1 else 0

        
        results.update({
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0
        })
        
        # 打印结果
        log_message("\nEvaluation Results:", self.verbose)
        log_message(f"  AUROC: {results['auroc']:.4f}", self.verbose)
        log_message(f"  AUPRC: {results['auprc']:.4f}", self.verbose)
        log_message(f"  F1 Score: {results['f1']:.4f}", self.verbose)
        log_message(f"  Precision: {results['precision']:.4f}", self.verbose)
        log_message(f"  Recall (Sensitivity): {results['recall']:.4f}", self.verbose)
        log_message(f"  Specificity: {results['specificity']:.4f}", self.verbose)
        log_message(f"  Brier Score: {results['brier_score']:.4f}", self.verbose)
        
        log_message("\nConfusion Matrix:", self.verbose)
        log_message(f"  TN: {tn}, FP: {fp}", self.verbose)
        log_message(f"  FN: {fn}, TP: {tp}", self.verbose)
        
        self.results = results
        return results

    def calculate_nri_idi(self, y_true: np.ndarray, p_old: np.ndarray, p_new: np.ndarray) -> Dict[str, float]:
        """
        Calculate Net Reclassification Improvement (NRI) and Integrated Discrimination Improvement (IDI).
        Continuous NRI is used.
        """
        log_message("Calculating NRI and IDI...", self.verbose)
        
        # Continuous NRI
        event_mask = (y_true == 1)
        nonevent_mask = (y_true == 0)
        
        p_up_event = np.sum(p_new[event_mask] > p_old[event_mask])
        p_down_event = np.sum(p_new[event_mask] < p_old[event_mask])
        n_event = np.sum(event_mask)
        
        p_up_nonevent = np.sum(p_new[nonevent_mask] > p_old[nonevent_mask])
        p_down_nonevent = np.sum(p_new[nonevent_mask] < p_old[nonevent_mask])
        n_nonevent = np.sum(nonevent_mask)
        
        if n_event == 0 or n_nonevent == 0:
            return {'nri': np.nan, 'idi': np.nan}
            
        nri_event = (p_up_event - p_down_event) / n_event
        nri_nonevent = (p_down_nonevent - p_up_nonevent) / n_nonevent
        nri = nri_event + nri_nonevent
        
        # IDI
        idi_event = np.mean(p_new[event_mask]) - np.mean(p_old[event_mask])
        idi_nonevent = np.mean(p_new[nonevent_mask]) - np.mean(p_old[nonevent_mask])
        idi = idi_event - idi_nonevent
        
        log_message(f"  Continuous NRI: {nri:.4f}", self.verbose)
        log_message(f"  IDI: {idi:.4f}", self.verbose)
        
        return {'nri': nri, 'idi': idi}

    def evaluate_time_to_event(self,
                              durations: np.ndarray,
                              events: np.ndarray,
                              risk_scores: np.ndarray) -> Dict[str, float]:
        """
        评估Time-to-Event AUC (Concordance Index)
        
        Args:
            durations: 到达事件的时间或删失时间
            events: 是否发生事件 (1=发生, 0=删失)
            risk_scores: 模型预测的风险得分(概率)
        """
        log_message("Evaluating Time-to-Event (Concordance Index)...", self.verbose)
        if not LIFELINES_AVAILABLE:
            log_message("lifelines not available, returning 0.0", self.verbose)
            return {'c_index': 0.0}
            
        try:
            # concordance_index expects an arrays of actual times and predicted surviving times (or -risk)
            # Higher risk score means lower survival time.
            c_index = concordance_index(durations, -risk_scores, events)
            log_message(f"  Concordance Index (C-index): {c_index:.4f}", self.verbose)
            return {'c_index': c_index}
        except Exception as e:
            log_message(f"C-index calculation failed: {e}", self.verbose)
            return {'c_index': 0.0}

    def calculate_clinical_time_gain(self,
                                    y_true: pd.Series,
                                    y_pred_proba: pd.Series,
                                    prediction_times: pd.Series,
                                    event_times: pd.Series,
                                    threshold: float = 0.5) -> Dict[str, Union[float, np.ndarray]]:
        """
        计算临床提前预警时间 (Clinical Time Gain)
        """
        log_message("Calculating Clinical Time Gain...", self.verbose)
        
        # 仅考虑真实发生事件的样本 (True Positives)
        mask = (y_true == 1) & (y_pred_proba >= threshold)
        
        if mask.sum() == 0:
            log_message("  No true positives found for time gain calculation.", self.verbose)
            return {'mean_time_gain_hours': 0.0, 'median_time_gain_hours': 0.0, 'time_gains_array': np.array([])}
            
        tp_pred_times = prediction_times[mask]
        tp_event_times = event_times[mask]
        
        time_gains = (tp_event_times - tp_pred_times)
        
        mean_gain = time_gains.mean()
        median_gain = time_gains.median()
        
        log_message(f"  Mean Clinical Time Gain: {mean_gain:.2f} hours", self.verbose)
        log_message(f"  Median Clinical Time Gain: {median_gain:.2f} hours", self.verbose)
        
        return {
            'mean_time_gain_hours': float(mean_gain),
            'median_time_gain_hours': float(median_gain),
            'time_gains_array': time_gains.values
        }

    def evaluate_fairness(self, y_true: np.ndarray, y_pred: np.ndarray, df_demo: pd.DataFrame, protected_attrs: List[str] = ['gender', 'age_group']) -> Dict[str, Any]:
        """
        Evaluate model fairness across different demographic groups.
        Calculates error rates (FPR, FNR) and AUROC per group.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels or probabilities
            df_demo: DataFrame containing demographic details synced with y_true
            protected_attrs: List of columns to check for fairness
            
        Returns:
            Dictionary with fairness metrics
        """
        log_message("Evaluating Fairness...", self.verbose)
        fairness_results = {}
        
        is_proba = (y_pred.dtype == float) and (y_pred.min() >= 0) and (y_pred.max() <= 1)
        
        for attr in protected_attrs:
            if attr not in df_demo.columns:
                log_message(f"  Attribute '{attr}' not found in demographics data. Skipping.", self.verbose)
                continue
                
            groups = df_demo[attr].unique()
            group_metrics = {}
            for g in groups:
                mask = (df_demo[attr] == g).values
                if np.sum(mask) == 0:
                    continue
                    
                y_true_g = y_true[mask]
                y_pred_g = y_pred[mask]
                
                # Check if both classes are present
                if len(np.unique(y_true_g)) < 2:
                    group_metrics[g] = {'auroc': np.nan, 'fpr': np.nan, 'fnr': np.nan}
                    continue
                    
                if is_proba:
                    auroc = roc_auc_score(y_true_g, y_pred_g)
                    preds_binary = (y_pred_g >= 0.5).astype(int)
                else:
                    auroc = np.nan
                    preds_binary = y_pred_g
                    
                cm = confusion_matrix(y_true_g, preds_binary)
                if cm.shape == (2,2):
                    tn, fp, fn, tp = cm.ravel()
                    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
                else:
                    fpr, fnr = np.nan, np.nan
                    
                group_metrics[g] = {'auroc': auroc, 'fpr': fpr, 'fnr': fnr}
                
            fairness_results[attr] = group_metrics
            
            # Log disparities
            if group_metrics:
                fprs = [m['fpr'] for m in group_metrics.values() if not pd.isna(m['fpr'])]
                if fprs:
                    max_fpr_diff = max(fprs) - min(fprs)
                    log_message(f"  [{attr}] Max FPR disparity: {max_fpr_diff:.4f}", self.verbose)
                
        return fairness_results
    
    def plot_roc_curve(self,
                      y_true: np.ndarray,
                      y_pred_proba: np.ndarray,
                      save_path: Optional[str] = None,
                      show: bool = True) -> None:
        """
        绘制ROC曲线
        
        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            save_path: 保存路径
            show: 是否显示
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        auroc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUROC = {auroc:.4f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            ensure_dir(os.path.dirname(save_path))
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            log_message(f"ROC curve saved to {save_path}", self.verbose)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_precision_recall_curve(self,
                                   y_true: np.ndarray,
                                   y_pred_proba: np.ndarray,
                                   save_path: Optional[str] = None,
                                   show: bool = True) -> None:
        """
        绘制Precision-Recall曲线
        
        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            save_path: 保存路径
            show: 是否显示
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        auprc = average_precision_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label=f'PR Curve (AUPRC = {auprc:.4f})', linewidth=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc='lower left')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            ensure_dir(os.path.dirname(save_path))
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            log_message(f"PR curve saved to {save_path}", self.verbose)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_calibration_curve(self,
                              y_true: np.ndarray,
                              y_pred_proba: np.ndarray,
                              n_bins: int = 10,
                              save_path: Optional[str] = None,
                              show: bool = True) -> None:
        """
        绘制校准曲线
        
        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            n_bins: 分箱数
            save_path: 保存路径
            show: 是否显示
        """
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_pred_proba, n_bins=n_bins
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, 's-',
                label='Model', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.0])
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.title('Calibration Curve')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            ensure_dir(os.path.dirname(save_path))
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            log_message(f"Calibration curve saved to {save_path}", self.verbose)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_confusion_matrix(self,
                            y_true: np.ndarray,
                            y_pred: np.ndarray,
                            save_path: Optional[str] = None,
                            show: bool = True) -> None:
        """
        绘制混淆矩阵热图
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            save_path: 保存路径
            show: 是否显示
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix')
        
        if save_path:
            ensure_dir(os.path.dirname(save_path))
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            log_message(f"Confusion matrix saved to {save_path}", self.verbose)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def explain_with_shap(self,
                         model: Any,
                         X: pd.DataFrame,
                         model_type: str = 'tree',
                         max_display: int = 20,
                         save_path: Optional[str] = None,
                         show: bool = True) -> Optional[Any]:
        """
        使用SHAP进行模型解释
        
        Args:
            model: 训练好的模型
            X: 特征数据
            model_type: 模型类型 ('tree' for XGBoost/LightGBM)
            max_display: 最多显示的特征数
            save_path: 保存路径
            show: 是否显示
        
        Returns:
            SHAP values
        """
        if not SHAP_AVAILABLE:
            log_message("SHAP not available, skipping explainability analysis", self.verbose)
            return None
        
        log_message("Computing SHAP values for model interpretation...", self.verbose)
        
        try:
            # 创建SHAP explainer
            if model_type == 'tree':
                explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.Explainer(model)
            
            # 计算SHAP值
            shap_values = explainer.shap_values(X)
            
            # Summary Plot - 全局特征重要性
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X, max_display=max_display, show=False)
            
            if save_path:
                summary_path = save_path.replace('.png', '_summary.png')
                ensure_dir(os.path.dirname(summary_path))
                plt.savefig(summary_path, dpi=300, bbox_inches='tight')
                log_message(f"SHAP summary plot saved to {summary_path}", self.verbose)
            
            if show:
                plt.show()
            else:
                plt.close()
            
            # Bar Plot - 特征重要性排序
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X, plot_type="bar",
                            max_display=max_display, show=False)
            
            if save_path:
                bar_path = save_path.replace('.png', '_bar.png')
                plt.savefig(bar_path, dpi=300, bbox_inches='tight')
                log_message(f"SHAP bar plot saved to {bar_path}", self.verbose)
            
            if show:
                plt.show()
            else:
                plt.close()
            
            log_message("SHAP analysis complete", self.verbose)
            
            return shap_values
        
        except Exception as e:
            log_message(f"SHAP analysis failed: {e}", self.verbose)
            return None
    
    def explain_single_prediction(self,
                                 model: Any,
                                 X_single: pd.DataFrame,
                                 model_type: str = 'tree',
                                 save_path: Optional[str] = None,
                                 show: bool = True) -> Optional[Any]:
        """
        解释单个预测
        
        Args:
            model: 训练好的模型
            X_single: 单个样本的特征数据
            model_type: 模型类型
            save_path: 保存路径
            show: 是否显示
        
        Returns:
            SHAP values
        """
        if not SHAP_AVAILABLE:
            log_message("SHAP not available, skipping single prediction explanation", self.verbose)
            return None
        
        log_message("Explaining single prediction...", self.verbose)
        
        try:
            # 创建SHAP explainer
            if model_type == 'tree':
                explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.Explainer(model)
            
            # 计算SHAP值
            shap_values = explainer.shap_values(X_single)
            
            # Force plot - 单个预测的可视化
            shap.initjs()
            force_plot = shap.force_plot(
                explainer.expected_value,
                shap_values[0] if len(shap_values.shape) > 1 else shap_values,
                X_single.iloc[0]
            )
            
            if save_path:
                ensure_dir(os.path.dirname(save_path))
                shap.save_html(save_path, force_plot)
                log_message(f"SHAP force plot saved to {save_path}", self.verbose)
            
            if show:
                display(force_plot)
            
            return shap_values
        
        except Exception as e:
            log_message(f"Single prediction explanation failed: {e}", self.verbose)
            return None
    
    def generate_evaluation_report(self,
                                  y_true: np.ndarray,
                                  y_pred_proba: np.ndarray,
                                  y_pred: Optional[np.ndarray] = None,
                                  model: Optional[Any] = None,
                                  X: Optional[pd.DataFrame] = None,
                                  output_dir: str = None,
                                  model_name: str = 'model') -> Dict[str, Any]:
        """
        生成完整的评估报告
        
        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            y_pred: 预测标签
            model: 训练好的模型(可选,用于SHAP)
            X: 特征数据(可选,用于SHAP)
            output_dir: 输出目录
            model_name: 模型名称
        
        Returns:
            评估结果字典
        """
        if output_dir is None:
            output_dir = FILE_PATHS.get('figure_dir', 'figures')
        
        ensure_dir(output_dir)
        
        log_message("="*60, self.verbose)
        log_message("Generating comprehensive evaluation report...", self.verbose)
        log_message("="*60, self.verbose)
        
        # 1. 评估指标
        results = self.evaluate_binary_classification(y_true, y_pred_proba, y_pred)
        
        # 2. ROC曲线
        self.plot_roc_curve(
            y_true, y_pred_proba,
            save_path=os.path.join(output_dir, f'{model_name}_roc_curve.png'),
            show=False
        )
        
        # 3. PR曲线
        self.plot_precision_recall_curve(
            y_true, y_pred_proba,
            save_path=os.path.join(output_dir, f'{model_name}_pr_curve.png'),
            show=False
        )
        
        # 4. 校准曲线
        self.plot_calibration_curve(
            y_true, y_pred_proba,
            save_path=os.path.join(output_dir, f'{model_name}_calibration_curve.png'),
            show=False
        )
        
        # 5. 混淆矩阵
        if y_pred is None:
            y_pred = (y_pred_proba >= 0.5).astype(int)
        
        self.plot_confusion_matrix(
            y_true, y_pred,
            save_path=os.path.join(output_dir, f'{model_name}_confusion_matrix.png'),
            show=False
        )
        
        # 6. SHAP可解释性分析
        if model is not None and X is not None:
            shap_values = self.explain_with_shap(
                model, X,
                save_path=os.path.join(output_dir, f'{model_name}_shap.png'),
                show=False
            )
            results['shap_values'] = shap_values
            
        # Optional dummy NRI/IDI if we had an old model (can't do automatically here without old probs)
        # We can just leave the methods available in the class.
        
        # 保存结果到文件
        results_df = pd.DataFrame([results])
        results_df.to_csv(
            os.path.join(output_dir, f'{model_name}_evaluation_results.csv'),
            index=False
        )
        
        log_message("="*60, self.verbose)
        log_message(f"Evaluation report saved to {output_dir}", self.verbose)
        log_message("="*60, self.verbose)
        
        return results


# ========== 便捷函数 ==========

def evaluate_model(y_true: np.ndarray,
                  y_pred_proba: np.ndarray,
                  model: Optional[Any] = None,
                  X: Optional[pd.DataFrame] = None,
                  output_dir: str = 'output/evaluation',
                  verbose: bool = True) -> Dict[str, Any]:
    """
    评估模型的便捷函数
    
    Args:
        y_true: 真实标签
        y_pred_proba: 预测概率
        model: 模型(可选)
        X: 特征数据(可选)
        output_dir: 输出目录
        verbose: 是否打印详细信息
    
    Returns:
        评估结果字典
    """
    evaluator = ModelEvaluator(verbose=verbose)
    return evaluator.generate_evaluation_report(
        y_true, y_pred_proba,
        model=model, X=X,
        output_dir=output_dir
    )
