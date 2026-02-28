
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# Add root folder to path to import predict_business_logic
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from predict_business_logic import PredictionBusinessLogic
except ImportError:
    PredictionBusinessLogic = None

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from .utils import load_artifact

def show_shap_analysis(conn):
    st.header("SHAP Analysis")
    if not SHAP_AVAILABLE:
        st.error("SHAP library is missing. Install with: pip install shap")
        return
    if PredictionBusinessLogic is None:
        st.error("PredictionBusinessLogic not found.")
        return
    
    # Load SHAP values
    try:
        models_df = pd.read_sql("SELECT model_name, model_type FROM models", conn)
        model_names = models_df['model_name'].tolist()
        selected_model = st.selectbox("Select Model for SHAP", model_names)
        
        if selected_model:
            model_type = models_df[models_df['model_name']==selected_model]['model_type'].values[0]
            
            logic = PredictionBusinessLogic(conn)
            with st.spinner("Loading SHAP values from DB via Logic Layer..."):
                shap_values, shap_data = logic.get_shap_values_for_view(model_type)
                
            if shap_values is not None and shap_data is not None:
                st.subheader("Summary Plot")
                
                fig, ax = plt.subplots()
                shap.summary_plot(shap_values, shap_data, show=False)
                st.pyplot(fig)
                plt.clf()
                
                st.subheader("Dependence Plot")
                cols = shap_data.columns.tolist()
                feat = st.selectbox("Select Feature", cols)
                
                fig2, ax2 = plt.subplots()
                shap.dependence_plot(feat, shap_values, shap_data, ax=ax2, show=False)
                st.pyplot(fig2)
                plt.clf()
                
            else:
                st.warning("SHAP values not found for this model.")
    except Exception as e:
        st.error(f"Error loading SHAP: {e}")
