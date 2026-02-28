import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Set the backend before importing pyplot
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from collections import defaultdict

# Create a directory for the plots
output_dir = 'patient_lab_plots'
os.makedirs(output_dir, exist_ok=True)

# Read the lab Excel file
file_path = 'lab_for_HELLP_0.xlsx'
df = pd.read_excel(file_path)

# Read the diagnosis Excel file
diagnosis_file_path = 'diagnosis_for_HELLP.xlsx'
diagnosis_df = pd.read_excel(diagnosis_file_path)

# Display basic information
print(f"Total records: {len(df)}")
print(f"Number of unique patients: {df['patientunitstayid'].nunique()}")

# Get unique lab names
lab_names = df['labname'].unique()
print(f"Unique lab names ({len(lab_names)}): {lab_names}")

# Group by patient
patient_groups = df.groupby('patientunitstayid')

def plot_unique_diagnoses(ax, patient_diagnoses, y_min, y_max):
    """
    Plot unique diagnoses with improved positioning to avoid overlaps.
    Same color diagnoses are treated as the same diagnosis type.
    
    Args:
        ax: Matplotlib axis object
        patient_diagnoses: DataFrame containing diagnosis data for a patient
        y_min: Minimum y-value of the plot
        y_max: Maximum y-value of the plot
    
    Returns:
        legend_elements: List of legend elements for diagnosis markers
    """
    if patient_diagnoses.empty:
        return []
    
    # Define colors for different ICD9 codes
    icd9_colors = {
        '642.50, O14.20': 'red',
        '287.5, D69.6': 'red',
        #'286.6, D65': 'purple',
        '584.9, N17.9': 'pink'
    }
    
    # Filter out diagnosis records without explicit color mappings (removes blue/unlabeled diagnoses)
    patient_diagnoses = patient_diagnoses[patient_diagnoses['icd9code'].isin(icd9_colors.keys())].copy()
    
    # If no diagnoses remain after filtering, return empty legend
    if patient_diagnoses.empty:
        return []
    
    # Add color column to the dataframe
    patient_diagnoses['color'] = patient_diagnoses['icd9code'].map(icd9_colors)
    
    # Group by offset and color, keeping one representative ICD9 code per group
    grouped_diagnoses = patient_diagnoses.groupby(['diagnosisoffset', 'color']).first().reset_index()
    
    # Calculate dynamic positioning to avoid overlaps
    # Sort by offset to process in chronological order
    grouped_diagnoses = grouped_diagnoses.sort_values('diagnosisoffset')
    
    # Track positions to avoid overlaps
    position_tracker = {}  # offset -> list of used y positions
    vertical_spacing = (y_max - y_min) * 0.05  # 5% of the y-range for spacing
    
    # Store positions for each diagnosis
    diagnosis_positions = {}
    
    # Assign positions to each diagnosis
    for idx, diagnosis in grouped_diagnoses.iterrows():
        offset = float(diagnosis['diagnosisoffset'])
        color = diagnosis['color']
        
        # Base position at 10% from bottom
        base_y = y_min + (y_max - y_min) * 0.1
        
        # Check for nearby diagnoses to avoid overlaps
        used_positions = []
        for existing_offset, positions in position_tracker.items():
            # If offsets are close (within 10 units), consider them for collision avoidance
            if abs(existing_offset - offset) < 10:
                used_positions.extend(positions)
        
        # Find an available position
        y_position = base_y
        position_attempts = 0
        while y_position in used_positions and position_attempts < 10:
            # Alternate between above and below the base position
            if position_attempts % 2 == 0:
                y_position = base_y + (position_attempts // 2 + 1) * vertical_spacing
            else:
                y_position = base_y - (position_attempts // 2 + 1) * vertical_spacing
            position_attempts += 1
            
            # Ensure we don't go out of bounds
            if y_position < y_min or y_position > y_max:
                y_position = base_y
                break
        
        # Record the position
        diagnosis_positions[idx] = y_position
        if offset not in position_tracker:
            position_tracker[offset] = []
        position_tracker[offset].append(y_position)
    
    # Plot each unique diagnosis by color
    legend_elements = []
    plotted_colors = set()
    color_labels = {}  # Map colors to descriptive labels
    
    # Create color labels that show all ICD9 codes for each color
    for _, diagnosis in patient_diagnoses.iterrows():
        color = diagnosis['color']
        icd9_code = str(diagnosis['icd9code'])
        if color not in color_labels:
            color_labels[color] = []
        if icd9_code not in color_labels[color]:
            color_labels[color].append(icd9_code)
    
    # Format labels to show all ICD9 codes for each color
    formatted_labels = {}
    for color, codes in color_labels.items():
        if len(codes) == 1:
            formatted_labels[color] = f'ICD9: {codes[0]}'
        else:
            formatted_labels[color] = f'ICD9: {", ".join(codes)}'
    
    for idx, diagnosis in grouped_diagnoses.iterrows():
        offset = float(diagnosis['diagnosisoffset'])
        color = diagnosis['color']
        
        # Add a marker point
        ax.scatter([offset], [diagnosis_positions[idx]], c=color, s=100, marker='v', 
                  edgecolors='black', linewidth=1, zorder=5)
        
        # Track unique colors for legend
        if color not in plotted_colors:
            from matplotlib.patches import Patch
            legend_elements.append(Patch(facecolor=color, label=formatted_labels[color]))
            plotted_colors.add(color)
            
    return legend_elements

# Process each patient
for patient_id, patient_data in patient_groups:
    print(f"\nProcessing patient {patient_id} with {len(patient_data)} records")
    
    # Create a pivot table with labresultoffset as index, labname as columns, and labresult as values
    # We need to handle duplicate offsets for the same lab by taking the mean
    pivot_data = patient_data.pivot_table(
        index='labresultoffset', 
        columns='labname', 
        values='labresult', 
        aggfunc='mean'
    )
    
    # Get diagnosis data for this patient
    patient_diagnoses = diagnosis_df[diagnosis_df['patientunitstayid'] == patient_id]
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot each lab metric
    for column in pivot_data.columns:
        # Remove NaN values for plotting
        valid_data = pivot_data[column].dropna()
        if len(valid_data) > 0:
            ax.plot(valid_data.index.astype(float), valid_data.values.astype(float), 
                   marker='o', label=column, linewidth=2, markersize=6)
    
    # Add diagnosis markers with ICD9 codes and different colors
    if not patient_diagnoses.empty and len(patient_diagnoses) > 0:
        # Get y-axis limits to position markers
        y_min, y_max = ax.get_ylim()
        
        # Plot unique diagnoses with improved positioning
        legend_elements = plot_unique_diagnoses(ax, patient_diagnoses, y_min, y_max)
        
        # Get current handles and labels (from the lab lines)
        line_handles, line_labels = ax.get_legend_handles_labels()
        
        # Combine line handles with diagnosis legend elements
        all_handles = list(line_handles) + legend_elements
        all_labels = list(line_labels) + [elem.get_label() for elem in legend_elements]
        
        # Create a single legend with both lab metrics and diagnosis markers
        ax.legend(all_handles, all_labels, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Customize the plot
    ax.set_xlabel('Lab Result Offset')
    ax.set_ylabel('Lab Results')
    ax.set_title(f'Lab Results Over Time for Patient {patient_id}')
    ax.grid(True, alpha=0.3)
    
    # Add diagnosis information to the title if available
    if not patient_diagnoses.empty:
        diagnosis_count = len(patient_diagnoses)
        unique_icd9 = len(set(patient_diagnoses['icd9code']))
        ax.set_title(f'Lab Results Over Time for Patient {patient_id} ({diagnosis_count} diagnoses, {unique_icd9} ICD9 codes)')
    
    # Improve layout to prevent legend cutoff
    plt.tight_layout()
    
    # Save the plot
    filename = f"{output_dir}/patient_{patient_id}_lab_results.png"
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Saved plot for patient {patient_id} as {filename}")

print(f"\nAll plots have been saved to the '{output_dir}' directory.")