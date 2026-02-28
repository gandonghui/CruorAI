import os
import streamlit as st

def render_sidebar():
    """Render the sidebar for navigation and database selection."""
    
    # 1. Database Selection
    st.sidebar.title("Experiments")
    db_files = [f for f in os.listdir('.') if f.endswith('.db')]
    
    if not db_files:
        st.sidebar.error("No database files (.db) found. Run run_split_pipeline.py first.")
        selected_db = None
    else:
        selected_db = st.sidebar.selectbox("Select Experiment DB", db_files)
    
    # 2. Page Navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", [
        "Overview",
        "Data Quality Review",
        "Data Preprocessing",
        "Feature Engineering",
        "Label Engineering",
        "Model Performance",
        "Hyperparameter Optimization",
        "Interpretability (SHAP)",
        "Patient View",
        "Pipeline Management"
    ])
    
    return selected_db, page
