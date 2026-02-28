
import streamlit as st
import pandas as pd
import plotly.express as px

def show_patient_view(conn):
    st.header("Patient Timeline")
    
    try:
        all_patients = pd.read_sql("SELECT patientunitstayid FROM patients", conn)
        search = st.text_input("Search Patient ID")
        if search:
            pat_id = int(search) if search.isdigit() else None
        else:
            pat_id = st.selectbox("Select Patient", all_patients['patientunitstayid'].head(100))
            
        if pat_id:
            df_labs = pd.read_sql("SELECT * FROM labs WHERE patientunitstayid = ?", conn, params=(pat_id,))
            df_diag = pd.read_sql("SELECT * FROM diagnoses WHERE patientunitstayid = ?", conn, params=(pat_id,))
            
            # Demographics
            st.subheader("Patient Demographics")
            
            # Try to load demographics from patients table if columns exist
            pat_full = pd.read_sql("SELECT * FROM patients WHERE patientunitstayid = ?", conn, params=(pat_id,))
            if not pat_full.empty:
                info = pat_full.iloc[0]
                col1, col2, col3, col4, col5 = st.columns(5)
                col1.metric("Age", info.get('age', 'N/A'))
                col2.metric("Gender", info.get('gender', 'N/A'))
                col3.metric("BMI", f"{info.get('admissionweight', 0) / ((info.get('admissionheight', 1)/100)**2):.1f}" if info.get('admissionheight') and info.get('admissionweight') else 'N/A')
                col4.metric("Weight", f"{info.get('admissionweight', 'N/A')} kg")
                col5.metric("Admission Dx", info.get('apacheadmissiondx', 'N/A'))
            
            st.subheader("Lab Trends")
            
            # Feature Importance Defaults
            default_labs = []
            try:
                    # Get available models
                models_df = pd.read_sql("SELECT model_name, model_type FROM models", conn)
                if not models_df.empty:
                    model_list = models_df['model_name'].tolist()
                    sel_model = st.selectbox("Select Model for Feature Importance Defaults", model_list, key='pat_view_model')
                    model_type = models_df[models_df['model_name']==sel_model]['model_type'].values[0]
                    
                    # Load importance
                    imp_df = pd.read_sql(f"SELECT * FROM {model_type}_feature_importance", conn)
                    
                    # Get all unique lab names to match against
                    all_labs = df_labs['labname'].unique() if not df_labs.empty else []
                    
                    top_features = imp_df.sort_values(by='importance', ascending=False)['feature'].head(20).tolist()
                    
                    found_labs = []
                    for feat in top_features:
                        for lab in all_labs:
                            if lab in feat: # Simple substring match
                                if lab not in found_labs:
                                    found_labs.append(lab)
                                break
                                
                    default_labs = found_labs[:5]
            except Exception as e:
                pass

            if not df_labs.empty:
                labs = df_labs['labname'].unique()
                # Use default_labs if valid, else first 3
                defaults = [l for l in default_labs if l in labs]
                if not defaults:
                    defaults = labs[:3] if len(labs) > 0 else []
                    
                sel_labs = st.multiselect("Select Labs", labs, default=defaults)
                subset = df_labs[df_labs['labname'].isin(sel_labs)].copy()
                subset['labresult'] = pd.to_numeric(subset['labresult'], errors='coerce')
                
                subset = subset.sort_values(by='labresultoffset')
                subset['labresultoffset_h'] = subset['labresultoffset'] / 60.0
                
                fig = px.line(subset, x='labresultoffset_h', y='labresult', color='labname', markers=True,
                                labels={'labresultoffset_h': 'Time (hours)', 'labresult': 'Result'})
                
                # Add Diagnosis Timestamps
                if not df_diag.empty:
                    # Define colors for different priorities
                    priority_colors = {
                        'Primary': 'red',
                        'Major': 'orange',
                        'Other': 'blue'
                    }
                    
                    for _, row in df_diag.iterrows():
                        # Ensure diagnosisoffset is valid
                        if pd.notna(row['diagnosisoffset']):
                            priority = row.get('diagnosispriority', 'Other')
                            color = priority_colors.get(priority, 'gray')
                            
                            fig.add_vline(
                                x=row['diagnosisoffset'] / 60.0, 
                                line_width=2, 
                                line_dash="dash", 
                                line_color=color,
                                annotation_text=str(row['icd9code']),
                                annotation_position="top right"
                            )
                            
                st.plotly_chart(fig, use_container_width=True)
                
            st.subheader("Diagnoses")
            st.dataframe(df_diag)
            
    except Exception as e:
        st.error(f"Error in Patient View: {e}")
