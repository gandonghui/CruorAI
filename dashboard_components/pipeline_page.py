
import streamlit as st
import pandas as pd

def show_pipeline_management(conn):
    st.header("Pipeline Management")
    
    st.info("Manage pipeline progress. Delete a step to force it to re-run on next execution.")
    
    try:
        # Load progress
        progress_df = pd.read_sql("SELECT * FROM pipeline_progress", conn)
        
        if progress_df.empty:
            st.warning("No pipeline steps completed yet.")
        else:
            st.dataframe(progress_df)
            
            # Delete Steps
            st.subheader("Reset Steps")
            
            # Create a form or buttons
            step_to_delete = st.selectbox("Select Step to Reset", progress_df['step_name'].unique())
            
            if st.button(f"Reset '{step_to_delete}'"):
                try:
                    cursor = conn.cursor()
                    cursor.execute("DELETE FROM pipeline_progress WHERE step_name = ?", (step_to_delete,))
                    conn.commit()
                    st.success(f"Step '{step_to_delete}' reset successfully. Re-run pipeline to execute it.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error deleting step: {e}")
                    
    except Exception as e:
            st.error(f"Error loading pipeline progress: {e}")
            # Likely table doesn't exist if pipeline never run with new code
            st.info("Pipeline progress table not found. Run the pipeline first.")
