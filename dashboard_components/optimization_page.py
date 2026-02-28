import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json

def show_optimization_results(conn):
    st.header("Hyperparameter Optimization Analysis")

    # 1. Load Data
    try:
        # Check if table exists first prevents ugly error
        cursor = conn.cursor()
        
        # Find all tables starting with optimization_history
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'optimization_history%'")
        tables = [row[0] for row in cursor.fetchall()]
        
        if not tables:
            st.info("No optimization history tables found. Run pipeline with optimization enabled first.")
            return

        dfs = []
        for table in tables:
            try:
                # Read each table
                sub_df = pd.read_sql(f"SELECT * FROM {table}", conn)
                # Ensure model_type is present (it should be, but just in case)
                if 'model_type' not in sub_df.columns:
                     # Infer from table name if possible?
                     # optimization_history_xgboost -> xgboost
                     if table.startswith('optimization_history_'):
                         model_name = table.replace('optimization_history_', '')
                         sub_df['model_type'] = model_name
                dfs.append(sub_df)
            except Exception as e:
                st.warning(f"Error reading table {table}: {e}")
                
        if not dfs:
            st.warning("Could not load any optimization data.")
            return
            
        # Concatenate all (pandas handles missing columns by filling NaN)
        df = pd.concat(dfs, ignore_index=True)
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return

    if df.empty:
        st.warning("Optimization history is empty.")
        return

    # 2. Filtering
    # If 'model_type' column exists, allow filtering
    if 'model_type' in df.columns:
        model_types = df['model_type'].unique()
        selected_model = st.selectbox("Select Model Type", model_types, index=0)
        df_filtered = df[df['model_type'] == selected_model].copy()
    else:
        df_filtered = df.copy()
        selected_model = "Unknown"

    st.subheader(f"Optimization History: {selected_model}")
    
    # Identify parameter columns (usually start with 'params_')
    param_cols = [c for c in df_filtered.columns if c.startswith('params_')]
    
    # 3. Best Trial Display
    if 'value' in df_filtered.columns:
        best_trial_idx = df_filtered['value'].idxmax()
        best_trial = df_filtered.loc[best_trial_idx]
        
        st.markdown("### 🏆 Best Trial")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Best Objective Value (AUC)", f"{best_trial['value']:.4f}")
            st.write(f"Trial #{best_trial['number']}")
        with c2:
            st.json({k.replace('params_', ''): v for k, v in best_trial.to_dict().items() if k in param_cols})

        # Load best params from metadata as double check
        try:
             cursor.execute("SELECT value FROM metadata WHERE key = ?", (f"best_params_{selected_model}",))
             row = cursor.fetchone()
             if row:
                 st.markdown("**(From Metadata Store)**")
                 st.json(json.loads(row[0]))
        except:
             pass

    st.markdown("---")

    # 4. Visualization
    
    # A. History Plot
    st.markdown("### 📈 Optimization History")
    if 'number' in df_filtered.columns and 'value' in df_filtered.columns:
        fig_history = px.scatter(df_filtered, x='number', y='value', 
                                title='Objective Value per Trial',
                                trendline='lowess')
        st.plotly_chart(fig_history, use_container_width=True)
    
    # B. Parallel Coordinates
    st.markdown("### 🕸️ Hyperparameter Relationships (Parallel Coordinates)")
    if param_cols and 'value' in df_filtered.columns:
        # Normalize for parallel coords if needed or just use px
        # px.parallel_coordinates handles visualization well
        
        # Select important params (top 5-6 variance?) or all if few
        dims = ['value'] + param_cols
        
        try:
            fig_pc = px.parallel_coordinates(df_filtered, dimensions=dims, 
                                           color='value',
                                           color_continuous_scale=px.colors.diverging.Tealrose,
                                           title="Parallel Coordinates Plot")
            st.plotly_chart(fig_pc, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate parallel coordinates: {e}")

    # C. Parameter Importance (Scatter plots)
    st.markdown("### 🔍 Parameter Slice Plots")
    if param_cols and 'value' in df_filtered.columns:
        selected_param = st.selectbox("Select Parameter to view impact", param_cols)
        
        fig_slice = px.scatter(df_filtered, x=selected_param, y='value', 
                             color='value',
                             title=f"Objective Value vs {selected_param}",
                             trendline='lowess')
        st.plotly_chart(fig_slice, use_container_width=True)

    # Raw Data
    with st.expander("View Raw Optimization Data"):
        st.dataframe(df_filtered)
