
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import sys
import re

# Add current directory to path to import config
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from config import DISEASE_CRITERIA, HELLP_LABS
except ImportError:
    print("Warning: Could not import config. using defaults.")
    DISEASE_CRITERIA = {}
    HELLP_LABS = []
    
from db_utils import save_cohort_to_db

def load_patient_demographics(patient_file='patient.csv'):
    """
    Loads patient demographics (gender, age, height, weight) from patient.csv.
    Returns a dataframe indexed by patientunitstayid.
    """
    print(f"Loading demographics from {patient_file}...")
    try:
        # Load only necessary columns
        df = pd.read_csv(patient_file, usecols=['patientunitstayid', 'gender', 'age', 'admissionheight', 'admissionweight', 'apacheadmissiondx'])
        
        # Clean Age
        # valid ages are strings, sometimes '> 89'.
        def clean_age(x):
            if isinstance(x, str):
                if '>' in x:
                    return 90
                try:
                    return int(x)
                except:
                    return np.nan
            return x
            
        df['age_clean'] = df['age'].apply(clean_age)
        
        # Clean Gender
        df['gender_clean'] = df['gender'].astype(str).str.title() # 'Female', 'Male'
        
        return df.set_index('patientunitstayid')
        
    except Exception as e:
        print(f"Error loading demographics: {e}")
        return None

def filter_patients_by_demographics(patient_ids, demographics_df, criteria):
    """
    Filters a set of patient IDs based on demographic criteria (gender, age).
    """
    if demographics_df is None or not criteria:
        return patient_ids
        
    gender_req = criteria.get('gender')
    age_min = criteria.get('age_min', 0)
    age_max = criteria.get('age_max', 120)
    
    print(f"  Filtering Demographics: Gender={gender_req}, Age=[{age_min}, {age_max}]")
    
    valid_pats = demographics_df.index.intersection(patient_ids)
    subset = demographics_df.loc[valid_pats]
    
    # Filter by Gender
    if gender_req:
        subset = subset[subset['gender_clean'] == gender_req]
        
    # Filter by Age
    subset = subset[(subset['age_clean'] >= age_min) & (subset['age_clean'] <= age_max)]
    
    return set(subset.index)

def find_patients_by_diagnosis(diagnosis_file, criteria):
    """
    Finds patients matching diagnosis keywords.
    """
    keywords = criteria.get('keywords', [])
    search_phrases = criteria.get('search_phrases', []) # Optional: exact phrases
    excluded_keywords = criteria.get('excluded_keywords', [])
    
    if not keywords and not search_phrases:
        print("  No diagnosis keywords specified. Skipping diagnosis search.")
        return set()

    print(f"  Scanning {diagnosis_file} for keywords...")
    print(f"  Include: {keywords} {search_phrases}")
    print(f"  Exclude: {excluded_keywords}")
    
    try:
        # Determine column to search (usually diagnosisstring or icd9code)
        # We'll read the header first
        header = pd.read_csv(diagnosis_file, nrows=0).columns
        diag_col = 'diagnosisstring' if 'diagnosisstring' in header else 'diagnosisstring' # Default assumption
        if 'diagnosisstring' not in header:
            # Fallback check
            for col in header:
                if 'diag' in col.lower() and 'string' in col.lower():
                    diag_col = col
                    break
        
        print(f"  Using diagnosis column: {diag_col}")
        
        # Iterative processing for large files
        matched_ids = set()
        chunksize = 100000
        
        for chunk in pd.read_csv(diagnosis_file, usecols=['patientunitstayid', diag_col], chunksize=chunksize):
            chunk[diag_col] = chunk[diag_col].fillna('').astype(str).str.lower()
            
            # Inclusion Logic
            # Match ANY keyword (OR logic usually, but user PPH said "postpartum, hemorrhage")
            # If search_phrases exists, match THOSE.
            # If keywords exists, match those.
            
            # Simple approach: Check if ANY included keyword is present
            mask = pd.Series(False, index=chunk.index)
            
            # Check phrases (exact match in string)
            for phrase in search_phrases:
                mask |= chunk[diag_col].str.contains(phrase.lower(), regex=False)
                
            # Check individual keywords
            for kw in keywords:
                # Use word boundary for short keywords if strictly needed, but broad match is usually safer for diagnosis strings
                mask |= chunk[diag_col].str.contains(kw.lower(), regex=False)
            
            # Exclusion Logic
            if excluded_keywords:
                exclude_mask = pd.Series(False, index=chunk.index)
                for kw in excluded_keywords:
                    exclude_mask |= chunk[diag_col].str.contains(kw.lower(), regex=False)
                
                mask &= (~exclude_mask)
            
            matched_ids.update(chunk.loc[mask, 'patientunitstayid'].unique())
            
        print(f"  Found {len(matched_ids)} patients matching diagnosis criteria.")
        return matched_ids
        
    except Exception as e:
        print(f"  Error searching diagnosis file: {e}")
        return set()



def create_split_manifest(
    disease_name='HELLP',
    pos_file=None, # If None, will generate from diagnosis file
    universe_file='diagnosis.csv',
    lab_file='lab.csv',
    patient_file='patient.csv',
    output_file=None,
    test_size=0.2,
    random_state=42,
    train_neg_ratio=5 # 1 positive : 5 negatives in training set
):
    if output_file is None:
        output_file = f'{disease_name}_split_manifest.csv'
        
    print(f"\nCreating split for {disease_name}...")
    
    # Get Criteria
    criteria = DISEASE_CRITERIA.get(disease_name, {})
    if not criteria:
        print(f"Warning: No criteria found for {disease_name} in config.")
    
    # Load Demographics
    demographics = load_patient_demographics(patient_file)
    
    # 1. Identify Positives
    pos_ids = set()
    
    # Strategy A: Explicit Positive File
    if pos_file and os.path.exists(pos_file):
        print(f"Loading positives from provided file: {pos_file}")
        try:
            if pos_file.endswith('.xlsx'):
                pos_df = pd.read_excel(pos_file)
            else:
                pos_df = pd.read_csv(pos_file)
            pos_ids = set(pos_df['patientunitstayid'].unique())
        except Exception as e:
            print(f"Error loading positive file: {e}")
            
    # Strategy B: Generate from Diagnosis Keywords
    else:
        print(f"No positive file provided. Generating from {universe_file} using keywords...")
        pos_ids = find_patients_by_diagnosis(universe_file, criteria)
        
    print(f"Initial Positives candidates: {len(pos_ids)}")

    # 2. Filter Positives by Demographics
    pos_ids = filter_patients_by_demographics(pos_ids, demographics, criteria)
    print(f"Positives after strict demographic filter: {len(pos_ids)}")

    if len(pos_ids) == 0:
        print("Error: No positive samples found. Check criteria or data files.")
        return

    # 3. Define Universe (Control Candidates)
    print(f"Loading Universe candidates from {universe_file}...")
    try:
        # Just read IDs
        universe_df = pd.read_csv(universe_file, usecols=['patientunitstayid'])
        universe_ids = set(universe_df['patientunitstayid'].unique())
    except Exception as e:
        print(f"Error loading universe: {e}")
        return

    # 4. Filter Universe/Controls by Demographics
    # Controls should generally match the risk population (e.g. Females for PPH)
    # UNLESS we want general population controls. 
    # Usually for PPH study, controls are other delivering women? 
    # Or just "Not PPH"? 
    # If criteria specifies Gender=Female, controls MUST be Female.
    
    universe_ids = filter_patients_by_demographics(universe_ids, demographics, criteria)
    print(f"Universe after demographic filter: {len(universe_ids)}")

    # 5. Define Negatives
    # Negatives = Universe - Positives
    neg_ids = universe_ids - pos_ids
    
    # Double check: ensure pos_ids are actually in universe_ids (demographics might differ if files mismatched)
    # Intersection
    pos_ids = pos_ids.intersection(universe_ids)
    
    print(f"Final Cohort -> Pos: {len(pos_ids)}, Neg: {len(neg_ids)}")
    
    # 6. Create Split
    data = []
    for pid in pos_ids:
        data.append({'patientunitstayid': pid, 'label': 1})
    for pid in neg_ids:
        data.append({'patientunitstayid': pid, 'label': 0})
        
    df = pd.DataFrame(data)
    
    # Global Downsampling of Negatives (Case-Control Design)
    if train_neg_ratio > 0:
        print(f"Applying global downsampling (1:{train_neg_ratio}) to create a balanced cohort...")
        n_pos = len(df[df['label'] == 1])
        n_neg_target = int(n_pos * train_neg_ratio)
        
        # Ensure max 1:5 ratio (positives >= 16.7%)
        max_negatives = n_pos * 5
        if n_neg_target > max_negatives:
            print(f"  Adjusting negative count from {n_neg_target} to {max_negatives} to ensure max 1:5 ratio.")
            n_neg_target = max_negatives
        
        pos_df = df[df['label'] == 1]
        neg_df = df[df['label'] == 0]
        
        if len(neg_df) > n_neg_target:
            base_neg_df = neg_df.sample(n=n_neg_target, random_state=random_state)
            # Keep the rest as 'ignore' for reference, but exclude from split
            discarded_neg_df = neg_df.drop(base_neg_df.index)
            discarded_neg_df['split_group'] = 'ignore'
            
            cohort_df = pd.concat([pos_df, base_neg_df])
        else:
            print(f"  Warning: Not enough negatives for 1:{train_neg_ratio}. Using all.")
            cohort_df = df.copy()
            discarded_neg_df = pd.DataFrame() # Empty
    else:
        cohort_df = df.copy()
        discarded_neg_df = pd.DataFrame()

    print(f"Effective Cohort Size: {len(cohort_df)} (Pos: {len(cohort_df[cohort_df['label']==1])}, Neg: {len(cohort_df[cohort_df['label']==0])})")

    # Split the Balanced Cohort
    X = cohort_df[['patientunitstayid']]
    y = cohort_df['label']
    
    if len(cohort_df) < 5:
            print("Not enough data to split.")
            return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    # Assign split groups
    cohort_idx = cohort_df.index
    # We need to map train/test indices back to cohort_df
    # Since train_test_split returns subsets (dataframes/series), we use their index
    cohort_df.loc[X_train.index, 'split_group'] = 'train'
    cohort_df.loc[X_test.index, 'split_group'] = 'test'
    
    # Recombine with discarded negatives
    if not discarded_neg_df.empty:
            # Ensure columns match
        df_final = pd.concat([cohort_df, discarded_neg_df])
    else:
        df_final = cohort_df
        
    print(f"Train: {len(X_train)} (Pos: {y_train.sum()})")
    print(f"Test: {len(X_test)} (Pos: {y_test.sum()})")
    
    df = df_final
        
    # df.to_csv(output_file, index=False)
    # print(f"Manifest saved to {output_file}")
        
    # Generate DB file
    if output_file.endswith('.csv'):
        db_file = output_file.replace('.csv', '.db')
    else:
        db_file = output_file
        if not db_file.endswith('.db'):
            db_file += '.db'
    
    
    # Merge demographics back for DB storage
    if demographics is not None:
        # demographics is indexed by patientunitstayid
        df = df.merge(demographics, left_on='patientunitstayid', right_index=True, how='left')

    save_cohort_to_db(df, lab_file=lab_file, diagnosis_file=universe_file, db_path=db_file)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--disease', type=str, default='HELLP', help='Disease name key in config')
    parser.add_argument('--pos_file', type=str, default=None, help='Optional pre-defined positive file')
    parser.add_argument('--ratio', type=int, default=5, help='Ratio of negatives to positives in training set')
    args = parser.parse_args()
    
    create_split_manifest(disease_name=args.disease, pos_file=args.pos_file, train_neg_ratio=args.ratio)
