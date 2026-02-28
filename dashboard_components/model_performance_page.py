
import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
import os
import glob
from PIL import Image

from .utils import load_model_results

def show_model_performance(conn, selected_db_name=""):
    st.header("Model Performance")

    # --- Part 1: Model Selection & Metrics from DB (Existing) ---
    with st.expander("Model Metrics from Database (Details)", expanded=False):
        try:
            models_df = pd.read_sql("SELECT model_name, model_type FROM models", conn)
            model_names = models_df['model_name'].tolist()
        except:
            model_names = []
            
        if not model_names:
            st.warning("No models found in DB.")
        else:
            selected_model = st.selectbox("Select Model (DB)", model_names)
            
            # Load Metrics
            metrics, cm = load_model_results(conn, selected_model)
            if metrics:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("AUROC", f"{metrics.get('auroc', 0):.4f}")
                c2.metric("AUPRC", f"{metrics.get('average_precision', 0):.4f}")
                c3.metric("F1 Score", f"{metrics.get('f1', 0):.4f}")
                c4.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
                
                # New Metrics (Optimization & Details)
                c5, c6, c7, c8 = st.columns(4)
                if 'brier_score' in metrics:
                    c5.metric("Brier Score", f"{metrics['brier_score']:.4f}", help="Lower is better")
                if 'specificity' in metrics:
                    c6.metric("Specificity", f"{metrics['specificity']:.4f}")
                if 'recall' in metrics:
                    c7.metric("Sensitivity", f"{metrics['recall']:.4f}")
                if 'precision' in metrics:
                    c8.metric("Precision", f"{metrics.get('precision', 0):.4f}")

                # Third Row: Value-added Metrics 
                c9, c10, c11, c12 = st.columns(4)
                if 'nri' in metrics:
                    c9.metric("NRI", f"{metrics.get('nri', 0):.4f}", help="Net Reclassification Improvement")
                if 'idi' in metrics:
                    c10.metric("IDI", f"{metrics.get('idi', 0):.4f}", help="Integrated Discrimination Improvement")
                if 'c_index' in metrics:
                    c11.metric("C-index", f"{metrics.get('c_index', 0):.4f}", help="Time-to-Event AUC")
                if 'clinical_time_gain' in metrics:
                    c12.metric("Time Gain", f"{metrics.get('clinical_time_gain', 0):.1f}h", help="Clinical Time Gain")

                st.json(metrics)
                
            # Load Feature Importance
            try:
                imp_df = pd.read_sql(f"SELECT * FROM {models_df[models_df['model_name']==selected_model]['model_type'].values[0]}_feature_importance", conn)
                fig = px.bar(imp_df.head(20), x='importance', y='feature', orientation='h', title="Top 20 Feature Importance")
                fig.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.info(f"Feature importance not found or error: {e}")

    # --- Part 2: Model Plots from Output Directory (New) ---
    st.markdown("---")
    st.header(f"Model Evaluation Plots (Filtered by DB: {selected_db_name})")
    
    OUTPUT_DIR = "output"
    
    if not os.path.exists(OUTPUT_DIR):
        st.warning(f"Output directory '{OUTPUT_DIR}' not found.")
        return

    # Iterate through Task directories
    all_task_dirs = [d for d in glob.glob(os.path.join(OUTPUT_DIR, "*")) if os.path.isdir(d)]
    
    # Filter based on DB name
    # Logic: DB name (e.g., HELLP.db) should contain the task name (e.g., HELLP)
    filtered_task_dirs = []
    
    # Identify known diseases from output structure first
    known_diseases = [os.path.basename(d) for d in all_task_dirs]
    
    # Check if any known disease matches the DB name
    match_found = False
    for task_dir in all_task_dirs:
        task_name = os.path.basename(task_dir)
        # Case insensitive match
        if task_name.lower() in selected_db_name.lower():
            filtered_task_dirs.append(task_dir)
            match_found = True
            
    if not filtered_task_dirs:
        if match_found: 
            # Should not reach here if match_found is True but list empty? logic check.
            pass
        else:
             # If no match found, maybe just show all? Or warning?
             # User requested "only display... corresponding", so show warning and nothing is safer than clutter.
             # But if naming is slightly off (e.g. hellp_v2 vs HELLP), user might see nothing.
             # Let's show a clear message.
             st.info(f"No output folder found matching '{selected_db_name}'. Displaying all available tasks.")
             filtered_task_dirs = all_task_dirs
    
    for task_dir in filtered_task_dirs:
        task_name = os.path.basename(task_dir)
        
        # Iterate through Model directories (starting with 'evaluation_')
        model_dirs = [d for d in glob.glob(os.path.join(task_dir, "evaluation_*")) if os.path.isdir(d)]
        
        if not model_dirs:
            continue
            
        st.subheader(f"Task: {task_name}")
        
        for model_dir in model_dirs:
            model_folder_name = os.path.basename(model_dir)
            model_name_clean = model_folder_name.replace("evaluation_", "").upper()
            
            st.markdown(f"#### Model: {model_name_clean}")
            
            # Find the 4 key plots
            # Expected patterns: *roc_curve.png, *pr_curve.png, *confusion_matrix.png, *calibration_curve.png
            img_roc = glob.glob(os.path.join(model_dir, "*roc_curve.png"))
            img_pr = glob.glob(os.path.join(model_dir, "*pr_curve.png"))
            img_cm = glob.glob(os.path.join(model_dir, "*confusion_matrix.png"))
            img_calib = glob.glob(os.path.join(model_dir, "*calibration_curve.png"))
            
            # Display in 4 columns
            cols = st.columns(4)
            
            # 1. ROC Curve
            with cols[0]:
                if img_roc:
                    st.image(img_roc[0], caption="ROC Curve", use_container_width=True)
                else:
                    st.info("ROC Curve not found")
            
            # 2. PR Curve
            with cols[1]:
                if img_pr:
                    st.image(img_pr[0], caption="PR Curve", use_container_width=True)
                else:
                    st.info("PR Curve not found")
            
            # 3. Confusion Matrix
            with cols[2]:
                if img_cm:
                    st.image(img_cm[0], caption="Confusion Matrix", use_container_width=True)
                else:
                    st.info("Confusion Matrix not found")
                    
            # 4. Calibration Curve
            with cols[3]:
                if img_calib:
                    st.image(img_calib[0], caption="Calibration Curve", use_container_width=True)
                else:
                    st.info("Calibration Curve not found")
            
            st.markdown("---")
