import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def show_label_engineering(conn):
    st.header("🏷️ Label Engineering & Target Analysis")
    st.markdown("Visualizes ISTH scoring mechanisms, Hybrid Rule matching, and Time-to-Event (Dynamic Horizons) targets.")
    
    try:
        # Load Patient Data
        patients_df = pd.read_sql("SELECT * FROM patients LIMIT 10000", conn)
        
        # Check if features table has dynamic targets
        try:
            features_df = pd.read_sql("SELECT patientunitstayid, dic_label, target_6h, target_24h, target_72h FROM features LIMIT 5000", conn)
            has_dynamic = 'target_6h' in features_df.columns
        except Exception:
            features_df = pd.DataFrame()
            has_dynamic = False

        if patients_df.empty:
            st.warning("No patient data available.")
            return
            
        tab1, tab2, tab3 = st.tabs([
            "1. ISTH / Hybrid Labels", 
            "2. Clinical Scenarios (Rules)", 
            "3. Dynamic Target Horizons"
        ])
        
        with tab1:
            st.subheader("Standardized Class Labeling (ISTH & Hybrid)")
            c1, c2 = st.columns(2)
            
            with c1:
                # ISTH Score Distribution
                if 'isth_score' in patients_df.columns:
                    fig_isth = px.histogram(
                        patients_df, x='isth_score', nbins=10,
                        title="ISTH Score Distribution",
                        labels={'isth_score': 'ISTH Score (0-8)'},
                        color_discrete_sequence=['#4C78A8']
                    )
                    # Center the bins
                    fig_isth.update_layout(xaxis=dict(tickmode='linear', tick0=0, dtick=1))
                    st.plotly_chart(fig_isth, use_container_width=True)
                else:
                    st.info("ISTH Score column not found in patients table.")
                    
            with c2:
                # DIC Label Distribution (0, 1, 2)
                label_col = 'dic_label' if 'dic_label' in patients_df.columns else ('label' if 'label' in patients_df.columns else None)
                if label_col:
                    label_counts = patients_df[label_col].value_counts().reset_index()
                    label_counts.columns = ['Label', 'Count']
                    # Map 0, 1, 2
                    label_map = {0: '0 - Normal', 1: '1 - Pre-DIC / Moderate', 2: '2 - Overt DIC / Severe'}
                    label_counts['Label Name'] = label_counts['Label'].map(label_map).fillna('Unknown')
                    
                    fig_pie = px.pie(
                        label_counts, names='Label Name', values='Count',
                        title="Final Class Label Distribution",
                        color='Label Name',
                        color_discrete_map={
                            '0 - Normal': '#8FBC8F',
                            '1 - Pre-DIC / Moderate': '#FFD700',
                            '2 - Overt DIC / Severe': '#CD5C5C'
                        }
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.info("No label columns found.")
                    
        with tab2:
            st.subheader("Hybrid Clinical Rule Breakdown")
            st.markdown("Shows how patients meet specific criteria depending on the disease scenario (e.g., TIC, HELLP, VTE).")
            
            st.info("Hybrid rules apply specific ICU criteria (e.g., INR > 1.5 & Fibrinogen < 150 mg/dL for TIC). In the pipeline execution, `generate_hybrid_labels` evaluates these before falling back to ISTH.")
            
            if 'isth_score' in patients_df.columns and 'dic_label' in patients_df.columns:
                # Attempt to infer discrepancies
                patients_df['ISTH_Inferred_Label'] = patients_df['isth_score'].apply(lambda s: 2 if s>=5 else (1 if s>=3 else 0))
                patients_df['Rule_Overridden'] = patients_df['ISTH_Inferred_Label'] != patients_df['dic_label']
                
                overridden = patients_df[patients_df['Rule_Overridden']]
                diff_count = len(overridden)
                total_count = len(patients_df)
                
                st.metric(
                    label="Patients Relabeled by Hybrid Rules", 
                    value=diff_count, 
                    delta=f"{(diff_count/total_count)*100:.1f}% of cohort",
                    delta_color="off"
                )
                
                if not overridden.empty:
                    st.write("Sample of Patients Modified by Scenario Rules:")
                    display_cols = ['patientunitstayid', 'isth_score', 'ISTH_Inferred_Label', 'dic_label']
                    st.dataframe(overridden[display_cols].head(15))
            else:
                st.markdown("Could not compute hybrid rule overrides. 'isth_score' or 'dic_label' missing from patients table.")

        with tab3:
            st.subheader("Dynamic Target Horizons (Time-to-Event)")
            if has_dynamic:
                st.markdown("Prediction targets calculated at multiple future horizons: **6h, 24h, 72h**.")
                
                targets = ['target_6h', 'target_24h', 'target_72h']
                available_targets = [t for t in targets if t in features_df.columns]
                
                if available_targets:
                    rates = []
                    for t in available_targets:
                        pos_rate = features_df[t].mean() * 100
                        rates.append({'Horizon': t.replace('target_', ''), 'Positive Rate (%)': pos_rate})
                        
                    rates_df = pd.DataFrame(rates)
                    fig_horizons = px.bar(
                        rates_df, x='Horizon', y='Positive Rate (%)',
                        title="Event Incidence by Prediction Horizon",
                        text_auto='.1f'
                    )
                    fig_horizons.update_traces(marker_color='#9370DB')
                    fig_horizons.update_layout(yaxis_title="Percent Positive (%)", xaxis_title="Prediction Horizon")
                    
                    c1, c2 = st.columns([2,1])
                    with c1:
                        st.plotly_chart(fig_horizons, use_container_width=True)
                    with c2:
                        st.dataframe(rates_df)
            else:
                st.info("Dynamic horizon targets (target_6h, target_24h) not found in the features table. Enable them in the pipeline configuration.")
                
    except Exception as e:
        st.error(f"Error loading label engineering data: {e}")
