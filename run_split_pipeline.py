"""
Script to run the Coagulation Prediction Pipeline with Stratified Split for Multiple Diseases and Models
Optimized for SQLite integration.
"""
import os
import pandas as pd
import shutil
import time
import json
from pipeline import CoagulationPredictionPipeline
from create_data_split import create_split_manifest
from config import HELLP_LABS, DIC_LABS, VTE_LABS, PH_LABS, DISEASE_CRITERIA, OPTUNA_CONFIG

# Configuration
DISEASE_CONFIG = {
    'PH': {
       'pos_file': None, # Use keywords from config.py
       'lab_list': PH_LABS,
       'manifest_file': 'PH.db'
    },
    'VTE': {
        'pos_file': None,
        'lab_list': VTE_LABS,
        'manifest_file': 'VTE.db' 
    },
    'HELLP': {
        'pos_file': None,
        'lab_list': HELLP_LABS,
        'manifest_file': 'HELLP.db'
    },
    'DIC': {
       'pos_file': None,
       'lab_list': DIC_LABS,
       'manifest_file': 'DIC.db'
    },
}

BASE_OUTPUT_DIR = 'output'

def run_disease_pipeline(disease_name, config, mode='train_eval'):
    """
    Run pipeline for a specific disease in a specific mode.
    
    Args:
        mode: 'train_eval' (Steps 1-7) or 'shap' (Step 8)
        
    Returns:
        List of result dictionaries
    """
    results_list = []
    
    print(f"\n{'='*80}")
    print(f"Starting Pipeline for Disease: {disease_name}")
    print(f"{'='*80}\n")
    
    pos_file = config['pos_file']
    lab_list = config['lab_list']
    manifest_file = config['manifest_file']
    
    # Manifest file IS the DB file now
    db_name = manifest_file
         
    # Check if DB exists
    if not os.path.exists(db_name):
        print(f"DB {db_name} not found. Creating...")
        create_split_manifest(disease_name=disease_name, pos_file=pos_file, output_file=db_name)
    else:
        print(f"Using existing DB: {db_name}")
        
    disease_output_dir = os.path.join(BASE_OUTPUT_DIR, disease_name)
    
    # Initialize Pipeline with DB Path
    pipeline = CoagulationPredictionPipeline(
        db_path=db_name,
        output_dir=disease_output_dir,
        verbose=True
    )
    
    try:
        # Step 1: Load Cohort (Always run to load manifest into memory)
        pipeline.step1_load_cohort()
        
        # Step 2: Extract Lab Data (Always run to load raw labs into memory, or we could skip if we trust step 3 input is not needed)
        # Actually Step 3 needs self.lab_data. If we skip Step 3, we don't need raw labs.
        # But let's run it for safety or checking. It's fast (read only).
        pipeline.step2_extract_lab_data(specific_lab_names=lab_list)
        
        # Step 3: Preprocess Data
        step3_name = "step3_preprocess_data"
        if pipeline.db.is_step_completed(step3_name):
            print(f"Skipping {step3_name} (already completed), reloading data...")
            pipeline.lab_data = pipeline.db.load_dataframe('preprocessed_labs')
        else:
            pipeline.step3_preprocess_data()
            pipeline.db.mark_step_completed(step3_name)
            
        # Step 4: Engineer Features
        step4_name = "step4_engineer_features"
        if pipeline.db.is_step_completed(step4_name):
             print(f"Skipping {step4_name} (already completed), reloading data...")
             pipeline.features = pipeline.db.load_dataframe('features')
        else:
             pipeline.step4_engineer_features()
             pipeline.db.mark_step_completed(step4_name)
             
        # Step 5: Create Labels
        step5_name = "step5_create_labels"
        if pipeline.db.is_step_completed(step5_name):
             print(f"Skipping {step5_name} (already completed), reloading data...")
             # 'features' table now contains labels if step 5 completed
             pipeline.features = pipeline.db.load_dataframe('features')
             if pipeline.features is not None and 'label' in pipeline.features.columns:
                 pipeline.labels = pipeline.features['label']
        else:
             # Sanity check: ensure no residual labels if we are re-running step 5
             if pipeline.features is not None:
                 pipeline.features = pipeline.features.drop(columns=['label', 'split_group'], errors='ignore')
                 
             pipeline.step5_create_labels()
             pipeline.db.mark_step_completed(step5_name)
        
        # Determine dynamic models based on sample size
        if hasattr(pipeline, 'labels') and pipeline.labels is not None:
             pos_count = int(pipeline.labels.sum())
        else:
             # Fallback if step is skipped and labels reloaded into features
             if pipeline.features is not None and 'label' in pipeline.features.columns:
                 pos_count = int(pipeline.features['label'].sum())
             else:
                 pos_count = 0
                 
        print(f"\n[Dynamic Routing] Detected {pos_count} positive cases for {disease_name}.")
        
        models_to_run = []
        if pos_count < 50 and pos_count > 0:
             print("[Dynamic Routing] Small sample size detected. Routing to specialized models (Bayesian LR, LR). Adding XGBoost for baseline comparison.")
             models_to_run = ['bayesian_lr', 'logistic_regression', 'xgboost']
        else:
             print("[Dynamic Routing] Sufficient sample size detected. Routing to complex models (XGBoost, LightGBM, STraTS, LR).")
             models_to_run = ['xgboost', 'lightgbm', 'logistic_regression', 'strats']
             
        # Check if stacking should be explicitly included
        if os.environ.get('RUN_STACKING') == '1':
             models_to_run.append('stacking')
             print("[Dynamic Routing] Stacking ensemble enabled via RUN_STACKING=1.")

        # Train & Evaluate Loop
        for model_type in models_to_run:
             print(f"\n--- Processing Model: {model_type} ---")
             
             
             # Optimization Step
             opt_step_name = f"step5_5_optimize_{model_type}"
             if pipeline.db.is_step_completed(opt_step_name):
                 print(f"Skipping optimization for {model_type} (already completed), loading best params...")
                 stored_params_str = pipeline.db.get_key_value(f"best_params_{model_type}")
                 if stored_params_str:
                     pipeline.best_params[model_type] = json.loads(stored_params_str)
                     print(f"Loaded params for {model_type}")
             else:
                 print(f"Running optimization for {model_type}...")
                 n_trials = OPTUNA_CONFIG.get('n_trials', 20)
                 pipeline.step5_5_optimize_hyperparameters(model_type=model_type, n_trials=n_trials)
                 pipeline.db.mark_step_completed(opt_step_name)

             # Train
             try:
                 pipeline.step6_train_model(model_type=model_type)
                 
                 # Evaluate
                 results = pipeline.step7_evaluate_model()
                 
                 # SHAP (run every time for now as it's part of requirements)
                 try:
                     pipeline.step8_shap_detailed_analysis()
                 except Exception as e:
                     print(f"SHAP failed: {e}")
                 
                 # Report Collection
                 if hasattr(pipeline, 'labels') and pipeline.labels is not None:
                      pos_count = int(pipeline.labels.sum())
                      neg_count = len(pipeline.labels) - pos_count
                      distribution = f"Pos: {pos_count}, Neg: {neg_count}"
                      total_patients = len(pipeline.labels)
                 else:
                      distribution = "N/A"
                      total_patients = 0
    
                 cm_str = (f"TP:{results.get('true_positives', 0)} "
                           f"TN:{results.get('true_negatives', 0)} "
                           f"FP:{results.get('false_positives', 0)} "
                           f"FN:{results.get('false_negatives', 0)}")
    
                 result_entry = {
                    'Disease': disease_name,
                    'Total': total_patients,
                    'Class Dist': distribution,
                    'Model': model_type,
                    'AUROC': f"{results.get('auroc', 0):.4f}",
                    'Confusion Matrix': cm_str,
                    'AP': f"{results.get('average_precision', 0):.4f}" # Add AP
                 }
                 results_list.append(result_entry)
                 
             except ImportError as e:
                 print(f"Skipping model {model_type} due to missing dependencies: {e}")
                 continue
             
    except Exception as e:
        print(f"\nPipeline Failed for {disease_name}: {e}")
        import traceback
        traceback.print_exc()
        
    return results_list

def main():
    print("starting Global Phase: Train and Evaluate All Diseases")
    all_results = []
    for disease, config in DISEASE_CONFIG.items():
        disease_results = run_disease_pipeline(disease, config)
        all_results.extend(disease_results)
    
    # Print Final Report
    if all_results:
        print("\n" + "="*100)
        print("EXECUTION REPORT")
        print("="*100)
        df_report = pd.DataFrame(all_results)
        print(df_report.to_string(index=False))

if __name__ == '__main__':
    main()
