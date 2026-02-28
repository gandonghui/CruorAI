import streamlit as st
import sqlite3
import os

# Import Components
from dashboard_components.sidebar import render_sidebar
from dashboard_components.overview_page import show_overview
from dashboard_components.data_preprocessing_page import show_data_preprocessing
from dashboard_components.feature_engineering_page import show_feature_engineering
from dashboard_components.label_engineering_page import show_label_engineering
from dashboard_components.model_performance_page import show_model_performance
from dashboard_components.model_explain_view import show_shap_analysis
from dashboard_components.patient_view import show_patient_view
from dashboard_components.pipeline_page import show_pipeline_management
from dashboard_components.optimization_page import show_optimization_results
from dashboard_components.data_quality_view import show_data_quality_view

# Page Config
st.set_page_config(layout="wide", page_title="Coagulation AI Dashboard")

# Database Connection
@st.cache_resource
def get_connection(db_path):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return conn

def main():
    st.title("🩸 Coagulation AI: Experiment Dashboard")

    # Render Sidebar
    selected_db, page = render_sidebar()
    if not selected_db:
        return

    conn = get_connection(selected_db)

    # Render selected page
    if page == "Overview":
        show_overview(conn)
    elif page == "Data Quality Review":
        show_data_quality_view(conn)
    elif page == "Data Preprocessing":
        show_data_preprocessing(conn)
    elif page == "Feature Engineering":
        show_feature_engineering(conn)
    elif page == "Label Engineering":
        show_label_engineering(conn)
    elif page == "Model Performance":
        show_model_performance(conn, selected_db)
    elif page == "Hyperparameter Optimization":
        show_optimization_results(conn)
    elif page == "Interpretability (SHAP)":
        show_shap_analysis(conn)
    elif page == "Patient View":
        show_patient_view(conn)
    elif page == "Pipeline Management":
        show_pipeline_management(conn)

if __name__ == "__main__":
    main()
