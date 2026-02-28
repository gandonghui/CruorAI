"""
Complete Pipeline - Coagulation Abnormality Prediction Model
End-to-end data processing, feature engineering, model training, and evaluation.
Optimized to use SQLite for data persistence.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Tuple
import os
import pickle
import matplotlib.pyplot as plt

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP library not installed. SHAP analysis will be skipped.")

from config import FILE_PATHS, RANDOM_SEED, MODEL_PARAMS
from utils import log_message, ensure_dir, print_data_summary, split_data_by_ratio
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_training import CoagulationPredictor
from model_evaluation import ModelEvaluator
from model_evaluation import ModelEvaluator
from sklearn.model_selection import train_test_split
from db_utils import DBHandler
from optimization import HyperparameterOptimizer

class CoagulationPredictionPipeline:
    """Coagulation Abnormality Prediction Pipeline using SQLite"""
    
    def __init__(self,
                 db_path: str,
                 output_dir: str = 'output',
                 verbose: bool = True):
        """
        Initialize Pipeline
        
        Args:
            db_path: Path to the SQLite database
            output_dir: Directory for artifacts that must be files (e.g. plots), though most go to DB.
            verbose: Print detailed logs
        """
        self.db_path = db_path
        self.output_dir = output_dir
        self.verbose = verbose
        
        # Initialize DB Handler
        self.db = DBHandler(db_path)
        
        # Components
        self.preprocessor = DataPreprocessor(verbose=verbose)
        self.feature_engineer = FeatureEngineer(verbose=verbose)
        self.predictor = None
        self.evaluator = ModelEvaluator(verbose=verbose)
        
        # Data State
        self.patient_ids = None
        self.lab_data = None
        self.features = None
        self.features = None
        self.labels = None
        self.best_params = {} # Store best params per model type
        
        # Ensure output directory exists (for fallback/plots)
        ensure_dir(output_dir)

    def step1_load_cohort(self) -> pd.DataFrame:
        """
        Step 1: Load patient cohort from Database
        """
        log_message("="*60, self.verbose)
        log_message("STEP 1: Loading patient cohort from DB", self.verbose)
        log_message("="*60, self.verbose)
        
        # Load from 'patients' table
        self.manifest_df = self.db.load_dataframe('patients')
        
        if self.manifest_df is None or self.manifest_df.empty:
            raise ValueError(f"No patient data found in {self.db_path}. Run create_data_split.py first.")
            
        self.patient_ids = set(self.manifest_df['patientunitstayid'].unique())
        
        counts = self.manifest_df['label'].value_counts()
        log_message(f"Loaded {len(self.patient_ids)} patients", self.verbose)
        log_message(f"Distribution: {counts.to_dict()}", self.verbose)
        
        return self.manifest_df
    
    def step2_extract_lab_data(self,
                              specific_lab_names: Optional[list] = None) -> pd.DataFrame:
        """
        Step 2: Extract Lab Data from Database
        """
        log_message("="*60, self.verbose)
        log_message("STEP 2: Extracting lab data from DB", self.verbose)
        log_message("="*60, self.verbose)
        
        if self.patient_ids is None:
            raise ValueError("Please run step1_load_cohort first")
            
        # Labs should already be in 'labs' table
        # We can query specific labs if needed, or load all
        
        if specific_lab_names:
            # Construct query for specific labs
            placeholders = ','.join(['?'] * len(specific_lab_names))
            query = f"labname IN ({placeholders})"
            # This logic in db_utils is simple 'condition' string, but here we need params.
            # Let's just load all and filter in memory for now if dataset < 2GB, 
            # OR improved DBHandler to handle params.
            # Given the previous code loaded all, let's try loading all.
            # But wait, create_data_split already filtered relevant labs? 
            # Usually create_data_split dumps relevant labs.
            pass
        
        self.lab_data = self.db.load_dataframe('labs')
        
        if self.lab_data is None or self.lab_data.empty:
             raise ValueError("No lab data found in 'labs' table.")
             
        if specific_lab_names:
            self.lab_data = self.lab_data[self.lab_data['labname'].isin(specific_lab_names)]
            
        log_message(f"Loaded {len(self.lab_data)} lab records", self.verbose)

        # Standardize columns if needed (assuming DB has correct names from create_data_split)
        
        print_data_summary(self.lab_data, "Lab Data")
        
        return self.lab_data
    
    def step3_preprocess_data(self) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Step 3: Preprocess Data
        """
        log_message("="*60, self.verbose)
        log_message("STEP 3: Preprocessing lab data", self.verbose)
        log_message("="*60, self.verbose)
        
        # Check if already processed in DB?
        # Ideally we re-run to ensure logic is fresh, or check 'preprocessed_labs' table
        # Let's re-run for safety unless explicitly cached in a table
        
        if self.lab_data is None:
            raise ValueError("Please run step2 first")
        
        preprocessed_data, missingness_indicators = self.preprocessor.preprocess_pipeline(
            self.lab_data,
            standardize=True # Enable Z-Score standardization per recommendation
        )
        
        # Ensure DQR reports are saved for the dashboard
        try:
            import json
            report_dir = os.path.join(self.output_dir, "reports")
            ensure_dir(report_dir)
            
            dqr_data = {
                'shape': list(self.lab_data.shape),
                'total_missing': int(self.lab_data['labresult'].isnull().sum()) if 'labresult' in self.lab_data.columns else 0
            }
            
            before_report = self.preprocessor.dqr_report.get('before', {})
            if 'missing_rates' in before_report and isinstance(before_report['missing_rates'], pd.DataFrame):
                dqr_data['missing_rate'] = before_report['missing_rates'].set_index('labname')['missing_rate'].to_dict()
            if 'physiological_invalid' in before_report and isinstance(before_report['physiological_invalid'], pd.DataFrame):
                dqr_data['physiological_plausibility'] = before_report['physiological_invalid'].to_dict(orient='records')
                
            with open(os.path.join(report_dir, 'dqr_report.json'), 'w', encoding='utf-8') as f:
                json.dump(dqr_data, f, indent=4, ensure_ascii=False)
            log_message("DQR report saved to JSON.", self.verbose)
        except Exception as e:
            log_message(f"Failed to save DQR report: {e}", self.verbose)

        self.lab_data = preprocessed_data
        
        # Save to DB for inspection/Dashboard
        self.db.save_dataframe(preprocessed_data, 'preprocessed_labs', if_exists='replace')
        if missingness_indicators is not None:
             self.db.save_dataframe(missingness_indicators, 'missingness', if_exists='replace')
        
        print_data_summary(preprocessed_data, "Preprocessed Lab Data")
        
        return preprocessed_data, missingness_indicators
    
    def step4_engineer_features(self) -> pd.DataFrame:
        """
        Step 4: Feature Engineering
        """
        log_message("="*60, self.verbose)
        log_message("STEP 4: Engineering features", self.verbose)
        log_message("="*60, self.verbose)
        
        if self.lab_data is None:
             raise ValueError("Please run step3 first")
             
        # Create Lab Features
        self.features = self.feature_engineer.create_feature_matrix(self.lab_data)
        
        # Create Patient Features (Demographics)
        # Load from 'patients' table
        patient_df = self.db.load_dataframe('patients')
        if patient_df is not None:
             patient_feats = self.feature_engineer.create_patient_features(patient_df)
             
             if not patient_feats.empty:
                  # Merge
                  if 'patientunitstayid' in self.features.columns:
                       self.features = pd.merge(self.features, patient_feats, on='patientunitstayid', how='left')
        
        print_data_summary(self.features, "Feature Matrix")
        
        # Save to DB
        self.db.save_dataframe(self.features, 'features', if_exists='replace')
        
        # 4.5 Check Multicollinearity (VIF) - Optional but recommended
        try:
             # Only check on numeric features
             vif_df = self.feature_engineer.check_multicollinearity(self.features, threshold=10.0)
             if not vif_df.empty:
                  self.db.save_dataframe(vif_df, 'vif_analysis', if_exists='replace')
                  log_message("VIF analysis saved to DB (vif_analysis)", self.verbose)
        except Exception as e:
             log_message(f"VIF check failed: {e}", self.verbose)

        return self.features

    def step5_create_labels(self) -> pd.Series:
        """
        Step 5: Label Assignment
        """
        log_message("="*60, self.verbose)
        log_message("STEP 5: Creating labels", self.verbose)
        log_message("="*60, self.verbose)
        
        if self.features is None:
             raise ValueError("Step 4 required")
        if self.manifest_df is None:
             self.step1_load_cohort()
             
        # Merge Labels
        # self.features has patientunitstayid
        # self.manifest_df has patientunitstayid, label, split_group
        
        merged = pd.merge(self.features, self.manifest_df[['patientunitstayid', 'label', 'split_group']], 
                          on='patientunitstayid', how='left')
                          
        self.features['split_group'] = merged['split_group']
        self.labels = merged['label']
        
        # Handle NaNs
        if self.labels.isna().any():
             log_message("Warning: Missing labels found. Filling with 0.", self.verbose)
             self.labels = self.labels.fillna(0).astype(int)
             
        log_message(f"Labels: {self.labels.sum()} Pos, {len(self.labels)-self.labels.sum()} Neg", self.verbose)
        
        # Update 'features' table with split_group and label for Dashboard easy access
        # We can just overwrite the features table since we added columns
        self.db.save_dataframe(merged, 'features', if_exists='replace') # Save merged version
        
        return self.labels

    def step5_5_optimize_hyperparameters(self, 
                                       model_type: str = 'xgboost',
                                       n_trials: int = 20) -> Dict[str, Any]:
        """
        Step 5.5: Hyperparameter Optimization
        """
        log_message("="*60, self.verbose)
        log_message(f"STEP 5.5: Optimizing hyperparameters for {model_type}", self.verbose)
        log_message("="*60, self.verbose)
        
        if self.features is None or self.labels is None:
             raise ValueError("Step 4 and 5 required")
             
        # Prepare Data (Dev set only)
        X = self.features.drop(columns=['label', 'split_group'], errors='ignore')
        y = self.labels
        
        if 'split_group' in self.features.columns:
             train_mask = self.features['split_group'] == 'train'
             X_dev = X[train_mask]
             y_dev = y[train_mask]
        else:
             raise ValueError("No split_group found.")
             
        # Optimize
        optimizer = HyperparameterOptimizer(model_type=model_type, 
                                            n_trials=n_trials,
                                            db_path=self.db_path, 
                                            verbose=self.verbose)
        
        # pass patientunitstayid as groups if available
        groups = None
        if 'patientunitstayid' in X_dev.columns:
            groups = X_dev['patientunitstayid']
            # Clean X_dev for optimization if needed? 
            # Actually CoagulationPredictor handles ID dropping internally for tree models.
            # But for STraTS we NEED IDs.
            # So we pass X_dev as is.
        
        best_params = optimizer.optimize(X_dev, y_dev, groups=groups)
        
        # Store in pipeline state
        self.best_params[model_type] = best_params
        
        # Save to DB metadata
        self.db.save_key_value(f"best_params_{model_type}", best_params)
        
        return best_params

    def step6_train_model(self,
                          model_type: str = 'xgboost',
                          val_size: float = 0.1,
                          params: Optional[Dict] = None) -> CoagulationPredictor:
        """
        Step 6: Train Model
        """
        log_message("="*60, self.verbose)
        log_message(f"STEP 6: Training model ({model_type})", self.verbose)
        log_message("="*60, self.verbose)
        
        if self.features is None or self.labels is None:
             raise ValueError("Step 4 and 5 required")
             
        # Data Prep
        X = self.features.drop(columns=['label', 'split_group'], errors='ignore')
        y = self.labels
        
        # Split
        if 'split_group' in self.features.columns:
             train_mask = self.features['split_group'] == 'train'
             test_mask = self.features['split_group'] == 'test'
             
             X_test = X[test_mask]
             y_test = y[test_mask]
             
             X_train_val = X[train_mask]
             y_train_val = y[train_mask]
             
             try:
                 X_train, X_val, y_train, y_val = train_test_split(
                     X_train_val, y_train_val,
                     test_size=val_size,
                     stratify=y_train_val,
                     random_state=RANDOM_SEED
                 )
             except:
                 X_train, X_val, y_train, y_val = train_test_split(
                     X_train_val, y_train_val,
                     test_size=val_size,
                     random_state=RANDOM_SEED
                 )
        else:
             # Random split fallback (shouldn't happen with correct pipeline)
             raise ValueError("No split_group found in features.")
             
        log_message(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}", self.verbose)
        
        # Train
        self.predictor = CoagulationPredictor(model_type=model_type, verbose=self.verbose)
        
        # Merge params if available
        # Priority: params arg > self.best_params > default (inside Predictor)
        final_params = MODEL_PARAMS.get(model_type, {}).copy()
        
        # If we have optimized params, update defaults
        if model_type in self.best_params:
            log_message(f"Using optimized parameters for {model_type}", self.verbose)
            final_params.update(self.best_params[model_type])
            
        # If manual params passed, update
        if params:
            final_params.update(params)
            
        # Update predictor params
        self.predictor.params = final_params
        
        imbalance_config = MODEL_PARAMS.get('imbalance', {})
        self.predictor.train(X_train, y_train, X_val, y_val, imbalance_method=imbalance_config.get('method', 'smote'))
        
        # Save Model to DB
        self.db.save_model(self.predictor, f"{model_type}_model", model_type)
        
        # Save Test Data (Artifact) for evaluation/SHAP
        self.X_test = X_test
        self.y_test = y_test
        self.db.save_artifact(f"{model_type}_test_data", (X_test, y_test), description="Test set for evaluation")
        
        return self.predictor
        
    def step7_evaluate_model(self) -> Dict[str, Any]:
        """
        Step 7: Evaluate Model
        """
        log_message("="*60, self.verbose)
        log_message("STEP 7: Evaluating model", self.verbose)
        log_message("="*60, self.verbose)
        
        if self.predictor is None:
             # Try load
             # We assume caller knows the model type from context, or we defaulting
             # But here we rely on state. If None, error.
             raise ValueError("Predictor not loaded. Run step6 first.")
             
        y_pred_proba = self.predictor.predict_proba(self.X_test)
        y_pred = self.predictor.predict(self.X_test)
        
        # Generate Report
        # Note: ModelEvaluator writes to disk usually. We can keep that for PDF reports,
        # but also capture metrics for DB.
        eval_dir = os.path.join(self.output_dir, f'evaluation_{self.predictor.model_type}')
        ensure_dir(eval_dir)
        
        results = self.evaluator.generate_evaluation_report(
            self.y_test, y_pred_proba, y_pred,
            model=self.predictor.model,
            X=self.X_test,
            output_dir=eval_dir,
            model_name=self.predictor.model_type
        )
        
        # Save Results to DB
        self.db.save_result(self.predictor.model_type, results)
        
        # Feature Importance
        importance_df = self.predictor.get_feature_importance()
        self.db.save_dataframe(importance_df, f'{self.predictor.model_type}_feature_importance', if_exists='replace')
        
        return results

    def step8_shap_detailed_analysis(self) -> None:
        """
        Step 8: SHAP Analysis
        """
        if not SHAP_AVAILABLE: return
        
        log_message("="*60, self.verbose)
        log_message("STEP 8: SHAP Analysis", self.verbose)
        log_message("="*60, self.verbose)
        
        if self.predictor is None: return
        
        model = self.predictor.model
        X_test = self.X_test
        
        # Drop IDs for SHAP
        cols_to_drop = ['patientunitstayid', 'labresultoffset', 'time']
        X_shap = X_test.drop(columns=[c for c in cols_to_drop if c in X_test.columns], errors='ignore')
        
        # Calculate SHAP (Simplified for DB storage)
        # We want to store the values to display in Streamlit
        try:
             explainer = None
             if self.predictor.model_type in ['xgboost', 'lightgbm', 'catboost']:
                  try:
                      explainer = shap.TreeExplainer(model)
                      shap_values = explainer.shap_values(X_shap)
                  except:
                      pass
             
             if explainer is None:
                  # Kernel Fallback (sample)
                  bg = shap.sample(X_shap, 20)
                  explainer = shap.KernelExplainer(self.predictor.predict_proba, bg)
                  shap_values = explainer.shap_values(X_shap)
             
             # Support binary classification list output
             if isinstance(shap_values, list):
                 # index 1 for positive class
                 sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
             else:
                 sv = shap_values
                 
             # Save SHAP values to DB
             self.db.save_artifact(f"{self.predictor.model_type}_shap_values", sv, "SHAP values for test set")
             self.db.save_artifact(f"{self.predictor.model_type}_shap_data", X_shap, "Data corresponding to SHAP values")
             
             log_message("SHAP values saved to DB.", self.verbose)
             
        except Exception as e:
             log_message(f"SHAP Error: {e}", self.verbose)

    def run_pipeline(self, manifest_file: str = None, 
                     specific_lab_names: list = None, 
                     model_type: str = 'xgboost',
                     n_trials: int = 20):
        """Run all steps"""
        # Step 1
        self.step1_load_cohort()
        # Step 2
        self.step2_extract_lab_data(specific_lab_names)
        # Step 3
        self.step3_preprocess_data()
        # Step 4
        self.step4_engineer_features()
        # Step 5
        self.step5_create_labels()
        
        self.step5_5_optimize_hyperparameters(model_type=model_type, n_trials=n_trials)
            
        # Step 6
        self.step6_train_model(model_type)
        # Step 7
        self.step7_evaluate_model()
        
