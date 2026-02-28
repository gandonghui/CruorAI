import streamlit as st
import pandas as pd
import json
import os

def show_data_quality_view(conn):
    """View generated Data Quality Reports (DQR)."""
    st.header("🔍 Data Quality Review")
    st.markdown("Review automated DQR metrics generated during preprocessing.")
    
    # Normally, DQR reports are saved as JSON files in the output directory
    report_dir = "output/reports"
    
    if not os.path.exists(report_dir):
        st.warning("No reports directory found. Run the preprocessing pipeline first.")
        return
        
    report_files = [f for f in os.listdir(report_dir) if f.endswith('.json') and 'dqr' in f.lower()]
    
    if not report_files:
        st.info("No DQR reports found. Run data_preprocessing pipeline with DQR enabled.")
        return
        
    selected_report = st.selectbox("Select DQR Report", report_files)
    
    if selected_report:
        report_path = os.path.join(report_dir, selected_report)
        try:
            with open(report_path, 'r') as f:
                dqr_data = json.load(f)
                
            st.subheader("Report Summary")
            st.write(f"**Shape:** {dqr_data.get('shape', 'N/A')}")
            st.write(f"**Total Missing Values:** {dqr_data.get('total_missing', 'N/A')}")
            
            # Display Missing Rate
            st.subheader("Missing Rate per Feature")
            if 'missing_rate' in dqr_data:
                missing_df = pd.DataFrame(list(dqr_data['missing_rate'].items()), columns=['Feature', 'Missing Rate'])
                st.dataframe(missing_df, hide_index=True)
                
            # Display other metrics if available
            if 'physiological_plausibility' in dqr_data:
                st.subheader("Physiological Plausibility (Outliers)")
                st.json(dqr_data['physiological_plausibility'])
                
        except Exception as e:
            st.error(f"Error reading report: {e}")

    st.markdown("---")
    st.header("📝 Training Process Logs")
    st.markdown("View the latest model training process logs.")
    
    log_path = os.path.join(report_dir, "training_log.txt")
    if os.path.exists(log_path):
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                logs = f.read()
            st.text_area("Training Logs", logs, height=300)
            
            # Add a button to clear logs
            if st.button("Clear Logs"):
                open(log_path, 'w').close()
                st.rerun()
        except Exception as e:
            st.error(f"Error reading training log: {e}")
    else:
        st.info("No training logs found yet. Run the complete pipeline to generate logs.")
