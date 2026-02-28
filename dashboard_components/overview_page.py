
import streamlit as st
import pandas as pd
import plotly.express as px

def show_overview(conn):
    st.header("Experiment Overview")
    
    # Load Patient Stats
    try:
        df_pat = pd.read_sql("SELECT * FROM patients", conn)
        st.metric("Total Patients", len(df_pat))
        
        # Calculate Train/Test Split Statistics
        if 'split_group' in df_pat.columns and 'label' in df_pat.columns:
            st.subheader("Split Statistics")
            
            # Filter relevant data
            df_active = df_pat[df_pat['split_group'].isin(['train', 'test'])]
            
            # Calculate counts
            stats = df_active.groupby(['split_group', 'label']).size().unstack(fill_value=0)
            
            # Ensure columns exist (in case of missing classes)
            if 0 not in stats.columns: stats[0] = 0
            if 1 not in stats.columns: stats[1] = 0
            
            # Display metrics
            c1, c2, c3, c4 = st.columns(4)
            
            train_pos = stats.loc['train', 1] if 'train' in stats.index else 0
            train_neg = stats.loc['train', 0] if 'train' in stats.index else 0
            test_pos = stats.loc['test', 1] if 'test' in stats.index else 0
            test_neg = stats.loc['test', 0] if 'test' in stats.index else 0
            
            c1.metric("Train Positive", int(train_pos))
            c2.metric("Train Negative", int(train_neg))
            c3.metric("Test Positive", int(test_pos))
            c4.metric("Test Negative", int(test_neg))
            
            # Create a summary dataframe for cleaner view
            summary_data = {
                'Split': ['Train', 'Test'],
                'Positive': [train_pos, test_pos],
                'Negative': [train_neg, test_neg],
                'Total': [train_pos + train_neg, test_pos + test_neg],
                'Pos Ratio': [f"{train_pos/(train_pos+train_neg):.1%}" if (train_pos+train_neg)>0 else "0%",
                               f"{test_pos/(test_pos+test_neg):.1%}" if (test_pos+test_neg)>0 else "0%"]
            }
            st.table(pd.DataFrame(summary_data))

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Label Distribution")
            if 'label' in df_pat.columns:
                # Filter out ignored patients for visualization
                if 'split_group' in df_pat.columns:
                    plot_df = df_pat[df_pat['split_group'] != 'ignore']
                    title_suffix = " (Balanced Cohort)"
                else:
                    plot_df = df_pat
                    title_suffix = ""

                fig = px.pie(plot_df, names='label', title=f"Class Balance{title_suffix}")
                st.plotly_chart(fig, use_container_width=True)
        
        with c2:
            st.subheader("Split Distribution")
            if 'split_group' in df_pat.columns:
                # Filter out ignore for bar chart too
                plot_split_df = df_pat[df_pat['split_group'] != 'ignore']
                fig = px.bar(plot_split_df, x='split_group', color='label', title="Train/Test Split (Effective)")
                st.plotly_chart(fig, use_container_width=True)
                
    except Exception as e:
        st.error(f"Could not load patient data: {e}")
