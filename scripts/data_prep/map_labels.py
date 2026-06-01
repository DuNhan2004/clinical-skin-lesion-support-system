import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pandas as pd
import numpy as np

def main():
    # Load the processed dataset
    print("Loading processed_derm12345.csv...")
    df = pd.read_csv('processed_derm12345.csv')
    
    # Define mapping dictionary
    mapping = {
        'Melanoma in situ': 'MEL',
        'Melanoma, NOS': 'MEL',
        'Melanoma Invasive': 'MEL',
        'Nevus': 'NV',
        'Basal cell carcinoma': 'BCC',
        'Squamous cell carcinoma, NOS': 'SCC',
        'Squamous cell carcinoma in situ': 'SCC',
        'Solar or actinic keratosis': 'AK',
        'Seborrheic keratosis': 'BKL',
        'Lichen planus like keratosis': 'BKL',
        'Solar lentigo': 'BKL',
        'Ink-spot lentigo': 'BKL',
        'Dermatofibroma': 'DF',
        'Angiokeratoma': 'VASC',
        'Hemangioma': 'VASC',
        'Lymphangioma': 'VASC',
        'Vascular spider': 'VASC',
        'Pyogenic granuloma': 'VASC',
        'Kaposi sarcoma': 'UNK',
        'Dermatofibrosarcoma protuberans': 'UNK',
        'Paget disease': 'UNK',
        'Lentigo simplex': 'UNK'
    }
    
    # Map diagnosis to class string
    df['class_label'] = df['diagnosis_3'].map(mapping)
    
    # Identify unmapped items (just in case)
    unmapped = df[df['class_label'].isna()]['diagnosis_3'].unique()
    if len(unmapped) > 0:
        print(f"WARNING: Unmapped diagnosis_3 values found: {unmapped}")
        # Drop them to be safe
        df = df.dropna(subset=['class_label'])
    
    # Create one-hot encoding columns
    classes = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
    for c in classes:
        df[c] = (df['class_label'] == c).astype(float)
        
    # Keep only image and one-hot columns
    cols_to_keep = ['image'] + classes
    df_labels = df[cols_to_keep]
    
    # Save the result
    output_file = 'derm12345_labels.csv'
    df_labels.to_csv(output_file, index=False)
    print(f"Successfully generated {output_file} with shape {df_labels.shape}")

    # Create metadata dataframe
    print("Generating metadata...")
    meta_cols = ['image', 'age_approx', 'anatom_site_general', 'sex']
    df_meta = df.copy()
    
    for col in meta_cols:
        if col not in df_meta.columns:
            df_meta[col] = None
            
    df_meta = df_meta[meta_cols]
    
    meta_output_file = 'derm12345_metadata.csv'
    df_meta.to_csv(meta_output_file, index=False)
    print(f"Successfully generated {meta_output_file} with shape {df_meta.shape}")

    # Display a sample of the output
    print("\nSample of labels output data:")
    print(df_labels.head())
    
    print("\nSample of metadata output data:")
    print(df_meta.head())

if __name__ == '__main__':
    main()
