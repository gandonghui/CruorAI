
import pickle
import json
import streamlit as st

def load_artifact(conn, name):
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT data FROM artifacts WHERE name = ?", (name,))
        row = cursor.fetchone()
        if row:
            return pickle.loads(row[0])
    except Exception as e:
        st.error(f"Error loading artifact {name}: {e}")
    return None

def load_model_results(conn, model_name):
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT metrics, confusion_matrix FROM model_results WHERE model_name = ?", (model_name,))
        row = cursor.fetchone()
        if row:
            return json.loads(row[0]), json.loads(row[1])
    except:
        return None, None
    return None, None
