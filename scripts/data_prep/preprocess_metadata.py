import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pandas as pd
import numpy as np

def preprocess_metadata(csv_path=None, df_input=None, output_csv="encoded_metadata.csv"):
    """
    Preprocesses dermatology metadata for a neural network.
    
    Args:
        csv_path (str): Path to the input CSV file.
        df_input (pd.DataFrame): Optional input dataframe (used if csv_path is None).
        output_csv (str): Path to save the processed CSV file.
        
    Returns:
        pd.DataFrame: Processed pandas DataFrame.
        np.ndarray: Feature matrix as a NumPy array (excluding the 'image' column).
    """
    
    # 1. Load Data
    if csv_path is not None:
        df = pd.read_csv(csv_path)
    elif df_input is not None:
        df = df_input.copy()
    else:
        raise ValueError("Must provide either csv_path or df_input")
        
    # Ensure necessary columns exist
    required_cols = ['image', 'anatom_site_general', 'sex', 'age_approx']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Create a copy for the output features
    df_features = pd.DataFrame()
    df_features['image'] = df['image']
    
    # ==========================================
    # RULE 1: Anatomical Site (One-hot encoding)
    # ==========================================
    # Define the 8 exact categories (derived from ISIC 2019 dataset standards)
    anatom_categories = [
        'head/neck', 'anterior torso', 'lower extremity', 
        'upper extremity', 'posterior torso', 'palms/soles', 
        'oral/genital', 'lateral torso'
    ]
    
    # pd.get_dummies automatically encodes NaNs as all zeros when dummy_na=False
    anatom_encoded = pd.get_dummies(df['anatom_site_general'])
    
    # Ensure all 8 categories exist as columns in the final dataframe
    # This prevents shape mismatch if a batch is missing a specific category
    for cat in anatom_categories:
        col_name = f"anatom_{cat.replace(' ', '_').replace('/', '_')}"
        if cat in anatom_encoded.columns:
            df_features[col_name] = anatom_encoded[cat].astype(int)
        else:
            df_features[col_name] = 0

    # ==========================================
    # RULE 2: Sex (One-hot encoding)
    # ==========================================
    sex_categories = ['male', 'female']
    sex_encoded = pd.get_dummies(df['sex'])
    
    for cat in sex_categories:
        col_name = f"sex_{cat}"
        if cat in sex_encoded.columns:
            df_features[col_name] = sex_encoded[cat].astype(int)
        else:
            df_features[col_name] = 0

    # ==========================================
    # RULE 3: Age (Numerical encoding)
    # ==========================================
    # Fill missing values explicitly with -5.0
    # No normalization applied as requested
    df_features['age_approx'] = df['age_approx'].fillna(-5.0).astype(float)
    
    # ==========================================
    # OUTPUT AND SAVING
    # ==========================================
    # Save processed data to a new CSV file
    if output_csv:
        df_features.to_csv(output_csv, index=False)
        print(f"Saved processed metadata to: {output_csv}")
        
    # Extract feature matrix (NumPy array) - excluding the 'image' ID column
    feature_columns = [col for col in df_features.columns if col != 'image']
    feature_matrix = df_features[feature_columns].to_numpy()
    
    return df_features, feature_matrix


def run_example():
    """Runs a minimal example to demonstrate the output format."""
    print("==============================================")
    print("   METADATA PREPROCESSING EXAMPLE RUN")
    print("==============================================\n")
    
    # Example input data including a row with completely missing metadata
    example_data = {
        'image': [
            'ISIC_0014928', 'ISIC_0059569', 'ISIC_0057086', 
            'ISIC_MISSING_ALL', 'ISIC_0030258'
        ],
        'age_approx': [
            30.0, 65.0, 80.0, 
            np.nan, 85.0
        ],
        'anatom_site_general': [
            'posterior torso', 'upper extremity', 'anterior torso', 
            np.nan, 'posterior torso'
        ],
        'sex': [
            'female', 'male', 'female', 
            np.nan, 'male'
        ]
    }
    df_input = pd.DataFrame(example_data)
    
    print("--- 1. INPUT DATA ---")
    print(df_input.to_string())
    print("\n")
    
    # Process the example data
    df_processed, feature_matrix = preprocess_metadata(csv_path=r"E:\pre-thesis\data\2019\dataset_22798_2533_8238_UNK_cropped\test\test_metadata.csv", output_csv=r"E:\pre-thesis\data\2019\dataset_22798_2533_8238_UNK_cropped\test\test_metadata_encoded.csv")
    
    print("\n--- 2. PROCESSED DATA (First 5 rows) ---")
    print(df_processed.head().to_string())
    
    print("\n--- 3. SHAPE OF FINAL DATAFRAME ---")
    print(f"Shape: {df_processed.shape} (Rows, Columns)")
    
    print("\n--- 4. NUMPY FEATURE MATRIX EXTRACTED ---")
    print(f"Array Shape (excluding 'image' ID): {feature_matrix.shape}")
    print("Sample vector for row 0 (ISIC_0014928):")
    print(feature_matrix[0])
    
    print("Sample vector for row 3 (ISIC_MISSING_ALL):")
    print(feature_matrix[3])


if __name__ == "__main__":
    run_example()
