import sqlite3
import pandas as pd
import numpy as np
import os
import pickle
import json
import io
from typing import Any, Optional, Dict, List, Union

class DBHandler:
    """
    Handles all interactions with the SQLite database.
    Replaces file-based caching and storage.
    """
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _get_conn(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_db(self):
        """Initialize base tables if they don't exist."""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        # Metadata table for pipeline state and cleanup
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        ''')
        
        # Model storage (BLOB)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS models (
                model_name TEXT PRIMARY KEY,
                model_type TEXT,
                data BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Evaluation results (JSON)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_results (
                model_name TEXT PRIMARY KEY,
                metrics JSON,
                confusion_matrix JSON,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # SHAP values storage (BLOB or specialized table)
        # We store SHAP values as BLOBs for now, linked to model and patient? 
        # Actually simplest is to store the whole SHAP array object as a BLOB 
        # keyed by model_name + '_shap'
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS artifacts (
                name TEXT PRIMARY KEY,
                data BLOB,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')


        # Pipeline progress tracking
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS pipeline_progress (
                step_name TEXT PRIMARY KEY,
                status TEXT,
                completed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def save_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = 'replace', index: bool = False):
        """Save a DataFrame to a table."""
        if df is None or df.empty:
            print(f"Warning: Empty DataFrame provided for {table_name}, skipping save.")
            return
            
        conn = self._get_conn()
        try:
            df.to_sql(table_name, conn, if_exists=if_exists, index=index)
            # Create index on patientunitstayid if it exists and we just replaced/created the table
            if 'patientunitstayid' in df.columns and if_exists == 'replace':
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_pid ON {table_name} (patientunitstayid)")
            print(f"Saved {len(df)} rows to table '{table_name}'.")
        except Exception as e:
            print(f"Error saving to {table_name}: {e}")
        finally:
            conn.close()

    def load_dataframe(self, table_name: str, condition: str = None) -> pd.DataFrame:
        """Load a DataFrame from a table."""
        conn = self._get_conn()
        try:
            query = f"SELECT * FROM {table_name}"
            if condition:
                query += f" WHERE {condition}"
            return pd.read_sql(query, conn)
        except Exception as e:
            # print(f"Error/Warning loading from {table_name}: {e}")
            return None
        finally:
            conn.close()
            
    def save_model(self, model: Any, model_name: str, model_type: str):
        """Save a Python object (model) as a BLOB."""
        conn = self._get_conn()
        try:
            # Serialize
            blob = pickle.dumps(model)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO models (model_name, model_type, data)
                VALUES (?, ?, ?)
            ''', (model_name, model_type, blob))
            conn.commit()
            print(f"Model '{model_name}' saved to DB.")
        except Exception as e:
            print(f"Error saving model {model_name}: {e}")
        finally:
            conn.close()
            
    def load_model(self, model_name: str) -> Any:
        """Load a Python object (model) from a BLOB."""
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT data FROM models WHERE model_name = ?", (model_name,))
            row = cursor.fetchone()
            if row:
                return pickle.loads(row[0])
            return None
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
            return None
        finally:
            conn.close()

    def save_artifact(self, name: str, data: Any, description: str = ""):
        """Save a generic artifact (like SHAP values list/array) as pickle BLOB."""
        conn = self._get_conn()
        try:
            blob = pickle.dumps(data)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO artifacts (name, data, description)
                VALUES (?, ?, ?)
            ''', (name, blob, description))
            conn.commit()
            print(f"Artifact '{name}' saved.")
        except Exception as e:
            print(f"Error saving artifact {name}: {e}")
        finally:
            conn.close()
            
    def load_artifact(self, name: str) -> Any:
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT data FROM artifacts WHERE name = ?", (name,))
            row = cursor.fetchone()
            if row:
                return pickle.loads(row[0])
            return None
        except Exception as e:
            # print(f"Artifact {name} not found or error: {e}")
            return None
        finally:
            conn.close()

    def save_key_value(self, key: str, value: Any):
        """Save a simple key-value pair (value serialized as string/JSON)."""
        conn = self._get_conn()
        try:
            # If not string, try json, else string
            if isinstance(value, (dict, list)):
                val_str = json.dumps(value)
            else:
                val_str = str(value)
                
            cursor = conn.cursor()
            cursor.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)", (key, val_str))
            conn.commit()
        except Exception as e:
            print(f"Error saving kv {key}: {e}")
        finally:
            conn.close()
            
    def get_key_value(self, key: str) -> str:
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM metadata WHERE key = ?", (key,))
            row = cursor.fetchone()
            if row:
                return row[0]
            return None
        finally:
            conn.close()
    
    def save_result(self, model_name: str, metrics: Dict, confusion_matrix: Any = None):
        """Save model evaluation results."""
        conn = self._get_conn()
        try:
            metrics_json = json.dumps(metrics)
            # handle confusion matrix (list of lists or similar)
            cm_json = json.dumps(confusion_matrix) if confusion_matrix is not None else None
            
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO model_results (model_name, metrics, confusion_matrix)
                VALUES (?, ?, ?)
            ''', (model_name, metrics_json, cm_json))
            conn.commit()
        except Exception as e:
            print(f"Error saving results for {model_name}: {e}")
        finally:
            conn.close()

    def execute_query(self, query: str, params: tuple = None):
        """Execute a raw SQL query (for creation/maintenance)."""
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)
            conn.commit()
        except Exception as e:
            print(f"Query error: {e}")
        finally:
            conn.close()

    def mark_step_completed(self, step_name: str):
        """Mark a pipeline step as completed."""
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO pipeline_progress (step_name, status, completed_at)
                VALUES (?, 'completed', CURRENT_TIMESTAMP)
            ''', (step_name,))
            conn.commit()
            print(f"Step '{step_name}' marked as completed.")
        except Exception as e:
            print(f"Error marking step {step_name} as completed: {e}")
        finally:
            conn.close()

    def delete_step_completion(self, step_name: str):
        """Delete a pipeline step completion record to force re-run."""
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM pipeline_progress WHERE step_name = ?", (step_name,))
            conn.commit()
            print(f"Step '{step_name}' completion record deleted.")
        except Exception as e:
            print(f"Error deleting step {step_name}: {e}")
        finally:
            conn.close()

    def is_step_completed(self, step_name: str) -> bool:
        """Check if a pipeline step is completed."""
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT status FROM pipeline_progress WHERE step_name = ? AND status = 'completed'", (step_name,))
            row = cursor.fetchone()
            return row is not None
        except Exception as e:
            print(f"Error checking step status for {step_name}: {e}")
            return False
        finally:
            conn.close()



# Legacy helper support for create_data_split.py compatibility during refactor
def save_cohort_to_db(cohort_df, lab_file, diagnosis_file, db_path):
    """
    Wrapper to maintain backward compatibility but use DBHandler logic where possible.
    """
    handler = DBHandler(db_path)
    
    # 1. Save Patients
    handler.save_dataframe(cohort_df, 'patients', if_exists='replace')
    
    # 2. Filter & Save Diagnoses and Labs (Streaming implementation for large files)
    # We can't easily load huge CSVs into DF then save, so we keep the chunking logic here
    # but adapt it to use the handler's connection if possible, or just standard sqlite3
    
    current_ids = set(cohort_df['patientunitstayid'].unique())
    
    conn = handler._get_conn() # Direct access for streaming
    try:
        print(f"  Filtering and saving diagnoses from {diagnosis_file}...")
        _stream_csv_to_db(conn, diagnosis_file, 'diagnoses', current_ids)
        
        print(f"  Filtering and saving labs from {lab_file}...")
        _stream_csv_to_db(conn, lab_file, 'labs', current_ids, 
                         cols_to_save=['patientunitstayid', 'labresultoffset', 'labname', 'labresult', 'labmeasurenamesystem'])
        
        print(f"Database setup complete at {db_path}")
    finally:
        conn.close()

def _stream_csv_to_db(conn, csv_file, table_name, filter_ids, cols_to_save=None, chunksize=100000):
    if not os.path.exists(csv_file):
        print(f"    Warning: File {csv_file} not found.")
        return

    first_chunk = True
    
    # Determine columns
    if cols_to_save is None:
        header = pd.read_csv(csv_file, nrows=0).columns.tolist()
        cols_to_save = header
        
    try:
        curr_count = 0
        for chunk in pd.read_csv(csv_file, usecols=cols_to_save, chunksize=chunksize):
            mask = chunk['patientunitstayid'].isin(filter_ids)
            filtered_chunk = chunk[mask]
            
            if not filtered_chunk.empty:
                filtered_chunk.to_sql(table_name, conn, if_exists='append' if not first_chunk else 'replace', index=False)
                curr_count += len(filtered_chunk)
                first_chunk = False
        
        print(f"    Saved {curr_count} rows to {table_name}.")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_id ON {table_name} (patientunitstayid)")
        
    except Exception as e:
        print(f"    Error processing {csv_file}: {e}")
