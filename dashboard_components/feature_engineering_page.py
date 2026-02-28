
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def show_feature_engineering(conn):
    st.header("Feature Engineering Analysis")
    st.info("Visualizing the transformation from Time-Series Data to Multi-dimensional Feature Matrix.")
    
    try:
        # Load Features (Limit to recent ones for speed, or select specific patient)
        # First, get a list of patients with features
        # We'll just fetch a small sample or unique IDs first
        patient_ids_df = pd.read_sql("SELECT DISTINCT patientunitstayid FROM features LIMIT 100", conn)
        
        if patient_ids_df.empty:
            st.warning("No features found in 'features' table.")
            return

        # 1. Diagnosis Importance Analysis (TF-IDF Text Features)
        st.subheader("Text Features: TF-IDF Diagnosis Weights")
        
        try:
            # TF-IDF features are usually prefixed with 'tfidf_' or 'word_' in the features table
            # Let's see if we have them in the recent features sample
            sample_features = pd.read_sql("SELECT * FROM features LIMIT 10", conn)
            
            # Find columns that look like TF-IDF features (from apacheadmissiondx)
            # Depending on how process_text_features named them, typical names:
            # tfidf_..., word_..., adm_dx_...
            # We know they come from 'apacheadmissiondx' and max_features=50
            tfidf_cols = [c for c in sample_features.columns if 'tfidf_' in c.lower() or 'dx_' in c.lower()]
            
            if not tfidf_cols:
                # If no clear prefix, we can try to find them by seeing if they exist and aren't standard labs
                st.info("No explicit TF-IDF feature columns (e.g. starting with 'tfidf_') found in the features table. Has text processing been run?")
                
                # Fallback to the original raw string counting for context
                pos_pat_df = pd.read_sql("SELECT apacheadmissiondx FROM patients WHERE label = 1", conn)
                if not pos_pat_df.empty:
                     st.markdown("**(Fallback) Raw Diagnosis Frequency (Positive Cases)**")
                     diag_counts = pos_pat_df['apacheadmissiondx'].value_counts().reset_index()
                     diag_counts.columns = ['Diagnosis', 'Count']
                     fig_diag = px.bar(
                         diag_counts.head(10), 
                         x='Count', y='Diagnosis', orientation='h',
                         title=f"Top 10 Raw Diagnoses"
                     )
                     fig_diag.update_layout(yaxis={'categoryorder': 'total ascending'}, height=300)
                     st.plotly_chart(fig_diag, use_container_width=True)
            else:
                # Calculate mean TF-IDF weight for positive vs negative cases
                # To do this efficiently, get average of these columns grouped by label
                query = f"SELECT label, " + ", ".join([f"AVG([{c}]) as [{c}]" for c in tfidf_cols]) + " FROM features GROUP BY label"
                avg_tfidf = pd.read_sql(query, conn)
                
                if not avg_tfidf.empty:
                    st.markdown("The following chart shows the **Average TF-IDF Weight** of extracted diagnosis keywords across Positive vs Negative cases.")
                    
                    # Melt the dataframe for plotting
                    melted = avg_tfidf.melt(id_vars=['label'], var_name='Keyword', value_name='Avg Weight')
                    melted['Status'] = melted['label'].map({1: 'Positive', 0: 'Negative', None: 'Unknown'})
                    
                    # Sort keywords by highest weight in positive cases
                    pos_weights = melted[melted['label'] == 1].sort_values('Avg Weight', ascending=False)
                    top_keywords = pos_weights['Keyword'].head(15).tolist()
                    
                    plot_df = melted[melted['Keyword'].isin(top_keywords)]
                    
                    fig_tfidf = px.bar(
                        plot_df, 
                        x='Avg Weight', 
                        y='Keyword', 
                        color='Status', 
                        barmode='group',
                        orientation='h',
                        title="Top 15 TF-IDF Keywords by Average Weight"
                    )
                    fig_tfidf.update_layout(yaxis={'categoryorder': 'total ascending'}, height=500)
                    st.plotly_chart(fig_tfidf, use_container_width=True)
                    
                    with st.expander("View Full TF-IDF Averages Matrix"):
                        st.dataframe(avg_tfidf.set_index('label').T)
                else:
                    st.info("No labeled data found to compare TF-IDF weights.")
                
        except Exception as e:
            st.warning(f"Could not load TF-IDF diagnosis data: {e}")

        st.divider()

        # 1.3 Demographics Analysis (Global)
        st.subheader("Demographics Distribution")
        try:
            demo_df = pd.read_sql("SELECT age, gender, label FROM patients", conn)
            if not demo_df.empty:
                d_col1, d_col2 = st.columns(2)
                
                with d_col1:
                    # Age Distribution
                    # Group by label if label exists and has multiple values
                    if 'label' in demo_df.columns and demo_df['label'].notnull().any():
                        demo_df['Status'] = demo_df['label'].map({1: 'Positive', 0: 'Negative'})
                        fig_age = px.histogram(demo_df, x='age', color='Status', barmode='overlay', title="Age Distribution by Status", nbins=40, opacity=0.7)
                    else:
                        fig_age = px.histogram(demo_df, x='age', title="Age Distribution", nbins=40)
                    st.plotly_chart(fig_age, use_container_width=True)
                    
                with d_col2:
                    # Gender Distribution
                    if 'label' in demo_df.columns and demo_df['label'].notnull().any():
                        # Calculate proportions
                        gender_counts = demo_df.groupby(['gender', 'Status']).size().reset_index(name='Count')
                        fig_gender = px.bar(gender_counts, x='gender', y='Count', color='Status', title="Gender Breakdown by Status", barmode='group')
                    else:
                        gender_counts = demo_df['gender'].value_counts().reset_index()
                        gender_counts.columns = ['gender', 'Count']
                        fig_gender = px.pie(gender_counts, values='Count', names='gender', title="Gender Distribution")
                    st.plotly_chart(fig_gender, use_container_width=True)
            else:
                st.info("No demographic data (age/gender) found in patients table.")
        except Exception as e:
            st.warning(f"Could not load demographic data: {e}")

        st.divider()

        # 1.5 Multicollinearity Analysis (VIF)
        st.subheader("Multicollinearity Analysis (VIF)")
        with st.expander("View VIF Details", expanded=False):
            try:
                vif_df = pd.read_sql("SELECT * FROM vif_analysis", conn)
                if not vif_df.empty:
                    st.markdown("""
                    **Variance Inflation Factor (VIF)** measures the correlation between features.
                    - VIF > 10: High correlation (consider removing)
                    - VIF > 5: Moderate correlation
                    """)
                    
                    c1, c2 = st.columns([2, 1])
                    with c1:
                         fig_vif = px.bar(vif_df.head(20), x='VIF', y='feature', orientation='h', title="Top 20 Features by VIF")
                         fig_vif.update_layout(yaxis={'categoryorder':'total ascending'})
                         st.plotly_chart(fig_vif, use_container_width=True)
                    with c2:
                         st.dataframe(vif_df)
                else:
                    st.info("VIF analysis empty or not run.")
            except Exception as e:
                 st.info(f"VIF analysis not found (run pipeline with VIF enabled): {e}")

        st.divider()

        # 2. Patient Selection
        st.sidebar.subheader("Configuration")
        selected_patient = st.sidebar.selectbox("Select Patient", patient_ids_df['patientunitstayid'])
        
        if not selected_patient:
            return

        # Load data for selected patient
        features_df = pd.read_sql(
            "SELECT * FROM features WHERE patientunitstayid = ?", 
            conn, 
            params=(selected_patient,)
        )
        
        if features_df.empty:
            st.error(f"No feature data found for patient {selected_patient}")
            return

        # Load raw/preprocessed data for comparison
        raw_df = pd.read_sql(
             "SELECT * FROM preprocessed_labs WHERE patientunitstayid = ?",
             conn,
             params=(selected_patient,)
        )
        
        # Determine available time points in features
        # We can select a specific prediction time point to analyze features AT THAT MOMENT.
        time_col = 'time' if 'time' in features_df.columns else 'labresultoffset'
        
        if time_col in features_df.columns:
            feature_times = features_df[time_col].sort_values().unique()
            selected_time = st.sidebar.select_slider(
                "Select Prediction Time Point (Minutes)", 
                options=feature_times,
                value=feature_times[-1] if len(feature_times) > 0 else None
            )
            # Filter features for this single time point
            current_features_df = features_df[features_df[time_col] == selected_time]
            if not current_features_df.empty:
                current_features = current_features_df.iloc[0]
            else:
                st.error("No features found for selected time.")
                return
        else:
            st.warning("'time' or 'labresultoffset' column not found in features. Showing first row.")
            current_features = features_df.iloc[0]
            selected_time = 0

        
        st.subheader(f"Patient: {selected_patient} | Time: {selected_time/60:.1f} hours")

        # Helper for safe formatting
        def safe_fmt(val, fmt="{:.2f}", default="-"):
            try:
                if pd.isna(val) or val is None:
                    return default
                return fmt.format(val)
            except:
                return default

        # --- Section 1: Basic Statistical Features ---
        st.markdown("### 1. Basic Statistical Features (Sliding Windows)")
        st.markdown("*Min, Max, Mean, Median, Std, CV within 6h, 12h, 24h windows*")
        
        # Identify available labs in features (heuristic: look for _mean_6h and check if value exists)
        available_cols = features_df.columns
        extracted_labs = set()
        for col in available_cols:
            if '_mean_6h' in col:
                # Only add if the value is not null for this patient/time
                if pd.notna(current_features.get(col)):
                    extracted_labs.add(col.replace('_mean_6h', ''))
        
        if not extracted_labs:
            st.warning("No statistical features found (looking for *_mean_6h patterns).")
            selected_stat_lab = None
        else:
            selected_stat_lab = st.selectbox("Select Lab for Statistical Analysis", sorted(list(extracted_labs)))
        
        if selected_stat_lab:
            # Prepare stats table data
            windows = [6, 12, 24]
            stats = ['min', 'max', 'mean', 'median', 'std', 'cv']
            stats_data = []
            
            for w in windows:
                row = {'Window': f'{w}h'}
                for s in stats:
                    feat_col = f"{selected_stat_lab}_{s}_{w}h"
                    val = current_features.get(feat_col, None)
                    row[s.capitalize()] = safe_fmt(val)
                stats_data.append(row)
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.table(pd.DataFrame(stats_data))
                
            with col2:
                # Plot Time Series with Window visualization
                # Get raw data for this lab
                lab_mask = raw_df['labname'].str.contains(selected_stat_lab, case=False, regex=False)
                lab_data = raw_df[lab_mask].sort_values('labresultoffset')
                
                if not lab_data.empty:
                    fig = go.Figure()
                    
                    # Full history line
                    fig.add_trace(go.Scatter(
                        x=lab_data['labresultoffset'] / 60,
                        y=lab_data['labresult'],
                        mode='lines+markers',
                        name='Raw Series',
                        line=dict(color='gray', width=1)
                    ))
                    
                    # Highlight the window (e.g., last 24h)
                    current_time_h = selected_time / 60
                    window_start_h = max(0, current_time_h - 24)
                    
                    fig.add_vrect(
                        x0=window_start_h, x1=current_time_h,
                        fillcolor="rgba(0,100,255,0.1)", layer="below", line_width=0,
                        annotation_text="24h Window", annotation_position="top left"
                    )
                    
                    # Add feature markers (e.g. Mean of 24h)
                    mean_24h_col = f"{selected_stat_lab}_mean_24h"
                    val = current_features.get(mean_24h_col, None)
                    if pd.notnull(val):
                        fig.add_trace(go.Scatter(
                            x=[current_time_h], y=[val],
                            mode='markers',
                            marker=dict(color='red', size=10, symbol='diamond'),
                            name='24h Mean'
                        ))
                        fig.add_hline(y=val, line_dash="dash", line_color="red", opacity=0.5, annotation_text=f"Mean: {safe_fmt(val)}")

                    fig.update_layout(
                        title=f"{selected_stat_lab}: Time Series & Feature Window",
                        xaxis_title="Time (Hours)",
                        yaxis_title="Value",
                        height=350,
                        margin=dict(l=0, r=0, t=30, b=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning(f"No raw data found for {selected_stat_lab}")

        st.divider()

        # --- Section 2: Dynamic Trend Features ---
        st.markdown("### 2. Dynamic Trend Features")
        st.markdown("*Velocity (1st Deriv), Acceleration (2nd Deriv), Relative Change*")
        
        # Focus on Platelets automatically if available, else let user choose
        trend_labs = [l for l in extracted_labs if 'platelet' in l.lower()]
        if not trend_labs:
            trend_labs = sorted(list(extracted_labs))
            
        selected_trend_lab = st.selectbox("Select Lab for Trend Analysis", trend_labs, index=0 if trend_labs else 0)
        
        if selected_trend_lab:
            # Velocity/Accel Window
            # Assuming default 6h or similar from config, usually in column name like `velocity_abs_6h`
            # Find relevant columns
            vel_cols = [c for c in current_features.index if selected_trend_lab in c and 'velocity' in c]
            acc_cols = [c for c in current_features.index if selected_trend_lab in c and 'acceleration' in c]
            
            # Display metrics
            cols = st.columns(4)
            
            # 1. Absolute Velocity
            abs_vel_col = next((c for c in vel_cols if 'abs' in c), None)
            val = current_features.get(abs_vel_col, None) if abs_vel_col else None
            cols[0].metric("Velocity (Abs)", safe_fmt(val, "{:.4f}"), delta_color="inverse")
            
            # 2. Relative Velocity (%)
            rel_vel_col = next((c for c in vel_cols if 'rel' in c), None)
            val = current_features.get(rel_vel_col, None) if rel_vel_col else None
            cols[1].metric("Velocity (Rel %)", safe_fmt(val, "{:.2f}%"), delta_color="inverse")
                
            # 3. Acceleration
            acc_col = next((c for c in acc_cols), None)
            val = current_features.get(acc_col, None) if acc_col else None
            cols[2].metric("Acceleration", safe_fmt(val, "{:.4f}"), help="Change in velocity over time")

            # 4. Rapid Decline Flag
            decline_col = f"{selected_trend_lab}_rapid_decline"
            val = current_features.get(decline_col, 0)
            is_decline = val == 1
            cols[3].metric("Rapid Decline Alert", "YES" if is_decline else "NO", label_visibility="visible")
        
        st.divider()

        # --- Section 3: Domain Knowledge Features ---
        st.markdown("### 3. Domain Knowledge Features")
        
        d_col1, d_col2 = st.columns(2)
        
        with d_col1:
            st.markdown("#### Clinical Scores")
            score_data = {}
            # Check for SOFA/SIRS
            if 'SOFA_coag_score' in current_features:
                score_data['SOFA Coagulation (0-4)'] = current_features['SOFA_coag_score']
            if 'SIRS_score' in current_features:
                score_data['SIRS Score (0-4)'] = current_features['SIRS_score']
            if 'temp_abnormal' in current_features:
                 score_data['Temp Abnormal'] = current_features['temp_abnormal']
            
            if score_data:
                st.table(pd.DataFrame(list(score_data.items()), columns=['Score Name', 'Value']))
            else:
                st.info("No Score features calculated.")

        with d_col2:
            st.markdown("#### Calculated Ratios")
            ratio_data = {}
            if 'shock_index' in current_features:
                ratio_data['Shock Index (HR/SBP)'] = f"{current_features['shock_index']:.2f}"
            if 'NLR' in current_features:
                ratio_data['NLR (Neutrophil/Lymphocyte)'] = f"{current_features['NLR']:.2f}"
            if 'PLR' in current_features:
                ratio_data['PLR (Platelet/Lymphocyte)'] = f"{current_features['PLR']:.2f}"
                
            if ratio_data:
                 st.table(pd.DataFrame(list(ratio_data.items()), columns=['Ratio Name', 'Value']))
            else:
                st.info("No Ratio features calculated.")

        st.divider()

        # --- Section 4: Interaction Features ---
        st.markdown("### 4. Interaction Features")
        
        # Coagulation Triad
        if 'coag_composite_risk' in current_features:
            st.markdown("#### Coagulation Triad Risk")
            # Create a gauge or simple metric
            risk_val = current_features['coag_composite_risk']
            # Risk calc: (1/Plt) * INR * (1/Fib)
            # Normal: (1/250) * 1.0 * (1/250) = small
            # Bad: (1/50) * 2.0 * (1/100) = larger
            
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_val,
                title = {'text': "Coagulation Composite Risk"},
                gauge = {'axis': {'range': [None, max(0.001, risk_val*1.5)]},
                         'bar': {'color': "darkred"}}
            ))
            fig_gauge.update_layout(height=250)
            
            i_col1, i_col2 = st.columns([1, 2])
            with i_col1:
                st.plotly_chart(fig_gauge, use_container_width=True)
            with i_col2:
                st.markdown("""
                **Formula**: (1/Platelets) × INR × (1/Fibrinogen)
                
                *Combines three key indicators. Higher values indicate higher risk of coagulation failure.*
                """)
                
                parts = []
                # Try to find components
                # Note: The column names in features might be like 'platelets x 1000_last'
                # or just 'platelets x 1000' if it wasn't pivoted with suffixes in a specific way?
                # Actually feature_engineering.py adds _min, _max etc, but maybe also raw values?
                # No, it seems to only keep aggregates? 
                # Wait, compute_statistical_features adds _last.
                
                if 'platelets x 1000_last' in current_features:
                     val = current_features['platelets x 1000_last']
                     parts.append(f"- Platelets: {val:.1f}")
                if 'PT - INR_last' in current_features:
                     val = current_features['PT - INR_last']
                     parts.append(f"- INR: {val:.2f}")
                if 'fibrinogen_last' in current_features:
                     val = current_features['fibrinogen_last']
                     parts.append(f"- Fibrinogen: {val:.1f}")
                
                if parts:
                    st.markdown("\n".join(parts))

        # Liver-Coag Interaction
        if 'liver_coag_interaction' in current_features:
             st.markdown("#### Liver-Coagulation Interaction (ALT × INR)")
             st.metric("Interaction Value", f"{current_features['liver_coag_interaction']:.2f}")

    except Exception as e:
        st.error(f"Error loading features or visualizing: {e}")
