"""
Hyperparameter Optimization Module using Optuna
"""

import optuna
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

from config import MODEL_PARAMS, OPTUNA_CONFIG, RANDOM_SEED
from model_training import CoagulationPredictor
from utils import log_message
from db_utils import DBHandler

class HyperparameterOptimizer:
    """Hyperparameter Optimizer using Optuna"""
    
    def __init__(self, 
                 model_type: str = 'xgboost',
                 n_trials: int = 20,
                 direction: str = 'maximize',
                 db_path: str = None,
                 verbose: bool = True):
        self.model_type = model_type
        self.n_trials = n_trials
        self.direction = direction
        self.db_path = db_path
        self.verbose = verbose
        self.best_params = None
        self.study = None
        

        
    def objective(self, trial, X: pd.DataFrame, y: pd.Series, groups: Optional[pd.Series] = None) -> float:
        """
        Optuna objective function
        """
        # Define search space based on model type
        params = self._get_search_space(trial)
        
        # Configure cross-validation
        # Use StratifiedGroupKFold if groups (patient IDs) are provided to avoid data leakage
        if groups is not None:
            cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
            splits = cv.split(X, y, groups=groups)
        else:
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
            splits = cv.split(X, y)
        
        fold_scores = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
            
            # Initialize model with trial parameters
            # Merge with default params to ensure all necessary keys exist (like n_jobs)
            default_params = MODEL_PARAMS.get(self.model_type, {}).copy()
            full_params = {**default_params, **params}
            
            # Create predictor instance with specific params
            predictor = CoagulationPredictor(
                model_type=self.model_type, 
                params=full_params,
                verbose=False
            )
            
            # Train
            try:
                predictor.train(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
                
                # Evaluate
                y_pred_proba = predictor.predict_proba(X_val_fold)
                score = roc_auc_score(y_val_fold, y_pred_proba)
                fold_scores.append(score)
            except Exception as e:
                # Prune failed trials
                if self.verbose:
                    print(f"Trial failed: {e}")
                raise optuna.exceptions.TrialPruned(f"Training failed: {e}")
        
        return np.mean(fold_scores)
        
    def _get_search_space(self, trial) -> Dict[str, Any]:
        """Define search space for the trial"""
        space = {}
        config = OPTUNA_CONFIG.get(self.model_type, {})
        
        for param, bounds in config.items():
            if isinstance(bounds, tuple) and len(bounds) == 2:
                if isinstance(bounds[0], int) and isinstance(bounds[1], int):
                    space[param] = trial.suggest_int(param, bounds[0], bounds[1])
                else:
                    space[param] = trial.suggest_float(param, bounds[0], bounds[1])
        
        return space

    def optimize(self, X: pd.DataFrame, y: pd.Series, groups: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Run the optimization process
        Args:
            X: Features
            y: Labels
            groups: Group labels (e.g. patient IDs) for GroupKFold
        """
        # Skip optimization for strats model due to long execution time, and stacking as it uses base estimators
        if self.model_type in ['strats', 'stacking']:
            log_message(f"Skipping Optuna optimization for {self.model_type} (using default params).", self.verbose)
            self.best_params = MODEL_PARAMS.get(self.model_type, {}).copy()
            return self.best_params

        log_message(f"Starting Optuna optimization for {self.model_type} with {self.n_trials} trials...", self.verbose)
        if groups is not None:
            log_message(f"Using GroupKFold with {groups.nunique()} groups.", self.verbose)
        
        self.study = optuna.create_study(direction=self.direction)
        
        func = lambda trial: self.objective(trial, X, y, groups)
        self.study.optimize(func, n_trials=self.n_trials)
        
        self.best_params = self.study.best_params
        
        log_message(f"Optimization finished.", self.verbose)
        log_message(f"Best trial value: {self.study.best_value:.4f}", self.verbose)
        log_message(f"Best parameters: {self.best_params}", self.verbose)
        
        # Save to DB if path provided
        if self.db_path:
            try:
                db = DBHandler(self.db_path)
                trials_df = self.study.trials_dataframe()
                
                # Add model type column for filtering
                trials_df['model_type'] = self.model_type
                
                # Save to specific table for this model type or general history
                # Using a table 'optimization_history_{model_type}'
                # Append to existing history
                table_name = f'optimization_history_{self.model_type}'
                print(f"DEBUG: Saving {len(trials_df)} trials to DB table {table_name}...")
                db.save_dataframe(trials_df, table_name, if_exists='append')
                print(f"DEBUG: Saved successfully.")
                log_message(f"Optimization history saved to DB table {table_name} ({len(trials_df)} trials).", self.verbose)
            except Exception as e:
                log_message(f"Error saving optimization history to DB: {e}", self.verbose)
        
        return self.best_params

if __name__ == "__main__":
    # Test script
    print("Testing HyperparameterOptimizer...")
    try:
        # Create dummy data
        X_dummy = pd.DataFrame(np.random.rand(100, 10), columns=[f"feat_{i}" for i in range(10)])
        y_dummy = pd.Series(np.random.randint(0, 2, 100))
        
        # Test with DB
        db_path = "test_optuna.db"
        optimizer = HyperparameterOptimizer(n_trials=2, db_path=db_path, verbose=True)
        best_params = optimizer.optimize(X_dummy, y_dummy)
        
        print("Test successful!")
        print(f"Check {db_path} for 'optimization_history' table.")
        
        # Verify DB content
        import sqlite3
        conn = sqlite3.connect(db_path)
        df = pd.read_sql(f"SELECT * FROM optimization_history_{optimizer.model_type}", conn)
        print("Optimization History in DB:")
        print(df)
        conn.close()
        
        # Test STraTS skipping
        print("\nTesting STraTS optimization skipping...")
        optimizer_strats = HyperparameterOptimizer(model_type='strats', n_trials=2, verbose=True)
        best_params_strats = optimizer_strats.optimize(X_dummy, y_dummy)
        print(f"STraTS params (should be default): {best_params_strats}")
        
        # Cleanup
        import os
        if os.path.exists(db_path):
            os.remove(db_path)
            print("Test DB removed.")
            
    except Exception as e:
        print(f"Test failed: {e}")
