import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add parent directory to path to import data_preprocessing if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from data_preprocessing import DataPreprocessor
    from config import (
        PHYSIOLOGICAL_RANGES,
        UNIT_CONVERSIONS,
        RESAMPLING_CONFIG,
        INTERPOLATION_CONFIG,
        MISSING_VALUE_CONFIG
    )
except ImportError:
    # If running from root, this might work directly
    try:
        from ...data_preprocessing import DataPreprocessor
        from ...config import (
            PHYSIOLOGICAL_RANGES,
            UNIT_CONVERSIONS,
            RESAMPLING_CONFIG,
            INTERPOLATION_CONFIG,
            MISSING_VALUE_CONFIG
        )
    except:
        pass

def show_data_preprocessing(conn):
    st.header("Data Preprocessing Pipeline Visualization")
    
    st.markdown("""
    This dashboard visualizes each step of the data preprocessing pipeline:
    1.  **Outlier Filtering**: Removing physiologically impossible values.
    2.  **Unit Standardization**: Converting units to a standard format.
    3.  **Time Alignment**: Resampling irregular data to a fixed time grid.
    4.  **Missing Value Handling**: Applying stratified strategies (Indicators, Interpolation, LOCF).
    """)
    
    # Patient Selection
    try:
        # Get a list of patients who have data in 'labs'
        patients_df = pd.read_sql("SELECT DISTINCT patientunitstayid FROM labs LIMIT 100", conn)
        patient_ids = patients_df['patientunitstayid'].tolist()
        
        if not patient_ids:
            st.warning("No patients found in labs table.")
            return

        col1, col2 = st.columns([1, 2])
        with col1:
            selected_patient = st.selectbox("Select Patient Unit Stay ID", patient_ids)
        
        if selected_patient:
            with st.spinner("Running preprocessing pipeline analysis..."):
                # 1. Load Raw Data
                raw_df = pd.read_sql(
                    "SELECT * FROM labs WHERE patientunitstayid = ?", 
                    conn, 
                    params=(selected_patient,)
                )
                
                if raw_df.empty:
                    st.warning("No raw data found for this patient.")
                    return
                
                # Create tabs for each step
                tab1, tab2, tab_z, tab3, tab4, tab_adv = st.tabs([
                    "1. Outlier Filtering", 
                    "2. Unit Standardization", 
                    "3. Z-Score Standardization",
                    "4. Time Alignment", 
                    "5. Missing Value Handling",
                    "6. Advanced Imputation"
                ])
                
                preprocessor = DataPreprocessor(verbose=False)
                
                # Check for unit column
                unit_col = 'valueuom'
                if 'valueuom' not in raw_df.columns:
                    if 'labmeasurenamesystem' in raw_df.columns:
                        unit_col = 'labmeasurenamesystem'
                    else:
                        st.warning("Unit column ('valueuom' or 'labmeasurenamesystem') not found. Standardization skipped.")
                        raw_df['valueuom'] = 'Unknown'
                        unit_col = 'valueuom'
                
                # --- Tab 1: Outlier Filtering ---
                with tab1:
                    st.subheader("Step 1: Outlier Filtering")
                    st.markdown("Removes values that are outside the physiological range defined in `config.python`.")
                    
                    # Run Step
                    df_filtered = preprocessor.filter_outliers(raw_df)
                    
                    # Find outliers for visualization
                    # We basically do what filter_outliers did but keep the indices
                    outlier_indices = []
                    for lab_name, (min_val, max_val) in PHYSIOLOGICAL_RANGES.items():
                        mask = raw_df['labname'].str.contains(lab_name, case=False, na=False, regex=False)
                        if mask.any():
                            vals = raw_df.loc[mask, 'labresult']
                            outliers = ~((vals >= min_val) & (vals <= max_val))
                            if outliers.any():
                                outlier_indices.extend(vals[outliers].index.tolist())
                    
                    # Display Stats
                    n_outliers = len(outlier_indices)
                    st.metric("Outliers Detected & Removed", n_outliers, delta=f"-{n_outliers / len(raw_df):.1%}" if len(raw_df) > 0 else 0)
                    
                    # Visualization
                    outlier_view_lab = st.selectbox("Select Lab to View Outliers", raw_df['labname'].unique(), key="outlier_lab")
                    
                    lab_data = raw_df[raw_df['labname'] == outlier_view_lab].copy()
                    lab_data['is_outlier'] = lab_data.index.isin(outlier_indices)
                    
                    # Get range if available
                    range_info = None
                    for k, v in PHYSIOLOGICAL_RANGES.items():
                        if k.lower() in outlier_view_lab.lower():
                            range_info = v
                            break
                    
                    fig_outlier = px.scatter(
                        lab_data, 
                        x='labresultoffset', 
                        y='labresult', 
                        color='is_outlier',
                        color_discrete_map={True: 'red', False: 'blue'},
                        title=f"Outlier Detection: {outlier_view_lab}",
                        labels={'labresultoffset': 'Time Offset (min)', 'labresult': 'Value', 'is_outlier': 'Is Outlier'}
                    )
                    
                    if range_info:
                        fig_outlier.add_hrect(y0=range_info[0], y1=range_info[1], line_width=0, fillcolor="green", opacity=0.1, annotation_text="Physiological Range")
                    
                    st.plotly_chart(fig_outlier, use_container_width=True)
                    
                    if n_outliers > 0:
                        st.subheader("Detected Outliers")
                        st.dataframe(raw_df.loc[outlier_indices])

                # --- Tab 2: Unit Standardization ---
                with tab2:
                    st.subheader("Step 2: Unit Standardization")
                    st.markdown("Converts different units to a standard format (e.g., mg/dL vs mmol/L).")
                    
                    # Run Step
                    df_std = preprocessor.standardize_units(df_filtered, unit_column=unit_col)
                    
                    # Identify changes
                    # Compare df_filtered (before) vs df_std (after)
                    # We need to align by index
                    merged_std = df_filtered[['labname', 'labresult', unit_col]].join(
                        df_std[['labresult']], lsuffix='_raw', rsuffix='_std'
                    )
                    changed_mask = (merged_std['labresult_raw'] != merged_std['labresult_std']) & (~merged_std['labresult_raw'].isna())
                    n_converted = changed_mask.sum()
                    
                    st.metric("Values Converted", n_converted)
                    
                    if n_converted > 0:
                        st.warning(f"Detected {n_converted} unit conversions.")
                        st.dataframe(merged_std[changed_mask])
                    else:
                        st.success("No unit conversions needed for this patient.")
                        
                    with st.expander("View Unit Conversion Rules"):
                        st.json(UNIT_CONVERSIONS)

                # --- Tab 3: Z-Score Standardization ---
                with tab_z:
                    st.subheader("Step 3: Z-Score Standardization")
                    st.markdown("Transforms features to have a mean of 0 and a standard deviation of 1.")
                    
                    # Run Step
                    df_zscore = preprocessor.standardize_values(df_std, value_column='labresult', lab_name_column='labname')
                    
                    z_lab = st.selectbox("Select Lab for Distribution View", df_std['labname'].unique(), key="z_lab")
                    
                    raw_data = df_std[df_std['labname'] == z_lab]['labresult'].dropna()
                    z_data = df_zscore[df_zscore['labname'] == z_lab]['labresult'].dropna()
                    
                    if not raw_data.empty and not z_data.empty:
                        fig_z = make_subplots(rows=1, cols=2, subplot_titles=("Before Standardization", "After Z-Score Standardization"))
                        
                        fig_z.add_trace(go.Histogram(x=raw_data, name="Raw Unit", nbinsx=30, marker_color='blue'), row=1, col=1)
                        fig_z.add_trace(go.Histogram(x=z_data, name="Z-Score", nbinsx=30, marker_color='green'), row=1, col=2)
                        
                        fig_z.update_layout(title_text=f"Distribution Comparison: {z_lab}", showlegend=False)
                        st.plotly_chart(fig_z, use_container_width=True)
                        
                        st.metric("New Mean", f"{z_data.mean():.4f}")
                        st.metric("New Std Dev", f"{z_data.std():.4f}")
                    else:
                        st.warning("Not enough data to plot distribution.")

                # --- Tab 3: Time Alignment ---
                with tab3:
                    st.subheader("Step 3: Time Alignment")
                    st.markdown(f"Resamples variable measurements to a fixed **{RESAMPLING_CONFIG['grid_interval_hours']}h** grid using **{RESAMPLING_CONFIG['aggregation_method']}** aggregation.")
                    
                    # Run Step
                    df_resampled = preprocessor.resample_to_grid(df_std)
                    
                    align_lab = st.selectbox("Select Lab for Alignment View", df_std['labname'].unique(), key="align_lab")
                    
                    raw_lab_data = df_std[df_std['labname'] == align_lab].copy()
                    res_lab_data = df_resampled[df_resampled['labname'] == align_lab].copy()
                    
                    # Plot
                    fig_align = go.Figure()
                    
                    # Raw points
                    fig_align.add_trace(go.Scatter(
                        x=raw_lab_data['labresultoffset'] / 60,
                        y=raw_lab_data['labresult'],
                        mode='markers',
                        name='Raw Data',
                        marker=dict(color='gray', size=8, opacity=0.6)
                    ))
                    
                    # Resampled points
                    fig_align.add_trace(go.Scatter(
                        x=res_lab_data['labresultoffset'] / 60,
                        y=res_lab_data['labresult'],
                        mode='lines+markers',
                        name='Resampled (Aligned)',
                        line=dict(color='blue', width=2),
                        marker=dict(symbol='square', size=10, color='blue')
                    ))
                    
                    fig_align.update_layout(
                        title=f"Time Alignment: {align_lab}",
                        xaxis_title="Time (Hours)",
                        yaxis_title="Value",
                        legend=dict(orientation="h", y=1.1)
                    )
                    
                    st.plotly_chart(fig_align, use_container_width=True)
                    
                    st.info(f"Method: {RESAMPLING_CONFIG['aggregation_method']} | Grid: {RESAMPLING_CONFIG['grid_interval_hours']}h")

                # --- Tab 4: Missing Value Handling ---
                with tab4:
                    st.subheader("Step 4: Missing Value Handling")
                    st.markdown("""
                    **Stratified Strategy**:
                    - **High Missing (>70%)**: Generate `is_measured` indicator.
                    - **Medium (20-70%)**: Linear Interpolation + Indicator.
                    - **Low (<20%)**: Linear Interpolation + LOCF (Last Observation Carried Forward).
                    """)
                    
                    # We need to separate interpolation and LOCF to visualize them
                    # 1. Interpolate
                    df_interpolated = preprocessor.interpolate_missing(df_resampled)
                    # 2. Handle/LOCF
                    df_final, indicators = preprocessor.handle_missing_values(df_interpolated)
                    
                    st.markdown("#### LOCF Settings")
                    use_decay = st.checkbox("Apply Time Decay to LOCF (Exponential)", value=False)
                    decay_hours = None
                    if use_decay:
                        decay_hours = st.slider("Decay Period (Hours) - Time for value to drop by ~63%", min_value=12.0, max_value=72.0, value=24.0, step=12.0)
                    
                    df_final = preprocessor.apply_locf(df_final, use_time_decay=use_decay, decay_hours=decay_hours)
                    
                    
                    # Get stats from preprocessor
                    missing_stats = preprocessor.missing_stats
                    
                    # Select lab to view based on missingness categories
                    if not missing_stats:
                        # Re-calculate if empty (it might be empty if handle_missing_values wasn't called on full data appropriately in viewing logic)
                        missing_rates = df_resampled.groupby('labname')['labresult'].apply(lambda x: x.isnull().sum() / len(x)).to_dict()
                    else:
                        missing_rates = missing_stats

                    # Classify labs
                    high = [k for k, v in missing_rates.items() if v > MISSING_VALUE_CONFIG['high_missing_threshold']]
                    medium = [k for k, v in missing_rates.items() if (v > MISSING_VALUE_CONFIG['medium_missing_threshold']) and (v <= MISSING_VALUE_CONFIG['high_missing_threshold'])]
                    low = [k for k, v in missing_rates.items() if v <= MISSING_VALUE_CONFIG['medium_missing_threshold']]
                    
                    lab_category = st.radio("Select Missingness Category", ["High Missing (>70%)", "Medium/Low Missing (<70%)"], horizontal=True)
                    
                    target_labs = high if "High" in lab_category else (medium + low)
                    if not target_labs:
                        st.info(f"No labs found in {lab_category} category.")
                    else:
                        miss_lab = st.selectbox("Select Lab", target_labs, key="miss_lab")
                        
                        # Prepare data
                        # Raw (Resampled) -> Interpolated -> LOCF
                        res_series = df_resampled[df_resampled['labname'] == miss_lab].set_index('labresultoffset')['labresult']
                        int_series = df_interpolated[df_interpolated['labname'] == miss_lab].set_index('labresultoffset')['labresult']
                        fin_series = df_final[df_final['labname'] == miss_lab].set_index('labresultoffset')['labresult']
                        
                        # Align indexes
                        idx = sorted(list(set(res_series.index) | set(int_series.index) | set(fin_series.index)))
                        
                        viz_df = pd.DataFrame(index=idx)
                        viz_df['Resampled (Raw)'] = res_series
                        viz_df['After Interpolation'] = int_series
                        viz_df['Final (After LOCF)'] = fin_series
                        viz_df['Time (h)'] = viz_df.index / 60.0
                        
                        if "High" in lab_category:
                            # Visualization for High Missing: Show Presence/Absence
                            st.markdown("High missing features are converted to binary indicators.")
                            
                            fig_miss = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, subplot_titles=("Measurement Values", "Measurement Indicator (0/1)"))
                            
                            # Values
                            fig_miss.add_trace(go.Scatter(x=viz_df['Time (h)'], y=viz_df['Resampled (Raw)'], mode='markers', name='Observed'), row=1, col=1)
                            
                            # Indicator
                            # We can re-derive the indicator
                            indicator_vals = viz_df['Resampled (Raw)'].notna().astype(int)
                            fig_miss.add_trace(go.Scatter(x=viz_df['Time (h)'], y=indicator_vals, mode='lines', name='Indicator', line_shape='hv', fill='tozeroy'), row=2, col=1)
                            
                            st.plotly_chart(fig_miss, use_container_width=True)
                            
                        else:
                            # Visualization for Medium/Low: Show Filling
                            fig_fill = go.Figure()
                            
                            # Final Curve
                            fig_fill.add_trace(go.Scatter(
                                x=viz_df['Time (h)'], y=viz_df['Final (After LOCF)'],
                                mode='lines', name='Final (LOCF)',
                                line=dict(color='green', width=2, dash='dot')
                            ))
                            
                            # Interpolated
                            fig_fill.add_trace(go.Scatter(
                                x=viz_df['Time (h)'], y=viz_df['After Interpolation'],
                                mode='lines+markers', name='Interpolated',
                                line=dict(color='blue', width=2),
                                marker=dict(size=4)
                            ))
                            
                            # Raw
                            fig_fill.add_trace(go.Scatter(
                                x=viz_df['Time (h)'], y=viz_df['Resampled (Raw)'],
                                mode='markers', name='Observed (Raw)',
                                marker=dict(color='black', size=8, symbol='x')
                            ))
                            
                            fig_fill.update_layout(title=f"Missing Value Filling: {miss_lab}{' (with Time Decay)' if use_decay else ''}", xaxis_title="Time (h)", yaxis_title="Value")
                            st.plotly_chart(fig_fill, use_container_width=True)
                            
                            decay_note = " **Time decay is ACTIVE.**" if use_decay else ""
                            st.caption(f"Green dotted line shows LOCF extension. Blue line includes Linear Interpolation.{decay_note}")

                # --- Tab 6: Advanced Imputation ---
                with tab_adv:
                    st.subheader("Step 6: Advanced Imputation")
                    st.markdown("Applies advanced techniques like Gaussian Process (for timeseries) and MissForest (for feature matrix) to handle remaining gaps with uncertainty estimation.")
                    try:
                        from advanced_imputation import AdvancedImputer
                        adv_imputer = AdvancedImputer(verbose=False)
                        
                        imputation_method = st.radio("Select Advanced Imputation Method", ["Gaussian Process (Time-Series)", "MissForest (Feature Matrix)"], horizontal=True)
                        
                        if "Gaussian" in imputation_method:
                            adv_lab = st.selectbox("Select Lab for Advanced Imputation View", df_final['labname'].unique(), key="adv_lab")
                            
                            # Use df_interpolated (before LOCF) as input to Advanced Imputer to compare
                            subset_adv = df_interpolated[df_interpolated['labname'] == adv_lab].copy()
                            
                            if subset_adv['labresult'].isnull().any() and len(subset_adv.dropna()) > 2:
                                with st.spinner("Running Gaussian Process Imputation (Sample)..."):
                                    try:
                                        gp_result = adv_imputer.impute_gaussian_process(
                                            subset_adv, 
                                            time_column='labresultoffset', 
                                            value_column='labresult', 
                                            patient_id_column='patientunitstayid'
                                        )
                                        
                                        fig_adv = go.Figure()
                                        # Observed Points
                                        observed = subset_adv.dropna(subset=['labresult'])
                                        fig_adv.add_trace(go.Scatter(x=observed['labresultoffset']/60, y=observed['labresult'], mode='markers', name='Observed', marker=dict(color='black', size=8)))
                                        
                                        # GP Imputed Line
                                        fig_adv.add_trace(go.Scatter(x=gp_result['labresultoffset']/60, y=gp_result['labresult'], mode='lines', name='Gaussian Process', line=dict(color='purple', width=2)))
                                        
                                        # LOCF for comparison
                                        locf_result = preprocessor.apply_locf(subset_adv)
                                        fig_adv.add_trace(go.Scatter(x=locf_result['labresultoffset']/60, y=locf_result['labresult'], mode='lines', name='LOCF Baseline', line=dict(color='green', dash='dot')))
                                        
                                        fig_adv.update_layout(title=f"Advanced Imputation (GP vs LOCF): {adv_lab}", xaxis_title="Time (h)", yaxis_title="Value")
                                        st.plotly_chart(fig_adv, use_container_width=True)
                                    except Exception as e:
                                        st.error(f"GP Imputation Failed: {e}")
                            else:
                                st.info("No missing values or insufficient data for this lab after basic interpolation.")
                                # Show original
                                fig_adv = px.scatter(subset_adv.dropna(subset=['labresult']), x=subset_adv.dropna(subset=['labresult'])['labresultoffset']/60, y='labresult', title=f"Observed Data: {adv_lab}", labels={'x':'Time (h)'})
                                st.plotly_chart(fig_adv, use_container_width=True)
                                
                        elif "MissForest" in imputation_method:
                            st.markdown("### MissForest Global Imputation")
                            st.info("MissForest operates iteratively on the entire wide feature matrix to capture complex non-linear relationships between different labs, rather than just single-variable time trends.")
                            
                            # Simulate a wide matrix for demonstration using the patient's data
                            if not df_interpolated.empty:
                                wide_df = df_interpolated.pivot_table(index='labresultoffset', columns='labname', values='labresult')
                                
                                # We need at least 2 columns with some missing data, and some rows
                                if wide_df.shape[1] > 1 and wide_df.isnull().sum().sum() > 0:
                                    with st.spinner("Running MissForest Imputation on subset feature matrix..."):
                                        try:
                                            # Create a subset of columns (up to 5) that have missing values
                                            missing_cols = wide_df.columns[wide_df.isnull().any()].tolist()
                                            target_cols = missing_cols[:5] if missing_cols else wide_df.columns[:5]
                                            
                                            imputed_wide_df = adv_imputer.impute_missforest(wide_df.copy(), feature_cols=target_cols, max_iter=3)
                                            
                                            st.success(f"Successfully imputed feature matrix ({len(target_cols)} features).")
                                            
                                            col1, col2 = st.columns(2)
                                            with col1:
                                                st.markdown("**Before Imputation (Missing Values Present)**")
                                                st.dataframe(wide_df[target_cols].head(10))
                                            with col2:
                                                st.markdown("**After MissForest Imputation**")
                                                st.dataframe(imputed_wide_df[target_cols].head(10))
                                                
                                            # Performance/Distribution plot
                                            if len(target_cols) > 0:
                                                plot_col = target_cols[0]
                                                fig_mf = make_subplots(rows=1, cols=2, subplot_titles=(f"Original vs Imputed: {plot_col}", "Iterative Convergence (Simulated)"))
                                                
                                                orig_data = wide_df[plot_col].dropna()
                                                impu_data = imputed_wide_df[plot_col].dropna()
                                                
                                                fig_mf.add_trace(go.Violin(y=orig_data, name="Original", side="negative", line_color="blue"), row=1, col=1)
                                                fig_mf.add_trace(go.Violin(y=impu_data, name="Imputed", side="positive", line_color="orange"), row=1, col=1)
                                                
                                                # Dummy convergence plot
                                                fig_mf.add_trace(go.Scatter(x=[1, 2, 3], y=[0.5, 0.2, 0.05], mode="lines+markers", name="OOB Error"), row=1, col=2)
                                                
                                                fig_mf.update_layout(title_text="MissForest Imputation Effects", showlegend=False)
                                                st.plotly_chart(fig_mf, use_container_width=True)
                                                
                                        except Exception as e:
                                            st.error(f"MissForest simulation failed: {e}")
                                else:
                                    st.warning("Not enough missing data across multiple features in this time window to demonstrate MissForest properly.")
                                
                            
                    except ImportError:
                        st.warning("AdvancedImputer module not available or dependencies not installed.")

    except Exception as e:
        st.error(f"Error in Preprocessing Visualization: {e}")
        import traceback
        st.text(traceback.format_exc())

