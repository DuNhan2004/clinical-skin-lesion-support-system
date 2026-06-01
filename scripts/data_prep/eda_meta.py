import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pandas as pd
import os

def main():
    # Path to the metadata CSV
    csv_path = r"E:\pre-thesis\data\2019\dataset_27103_2533_8238_UNK_cropped\train\train_metadata.csv"
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
        
    # Read the CSV
    df = pd.read_csv(csv_path)
    
    print("="*50)
    print("EXPLORATORY DATA ANALYSIS: train_metadata.csv")
    print("="*50)
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print("-"*50)
    
    # Check null values
    print("NULL VALUES COUNT:")
    print(df.isnull().sum())
    print("-"*50)
    
    # Check unique values in specific columns
    columns_to_check = ['age_approx', 'anatom_site_general', 'sex']
    
    for col in columns_to_check:
        if col in df.columns:
            print(f"UNIQUE VALUES IN '{col.upper()}':")
            # Count including NaN (dropna=False) so we see them
            counts = df[col].value_counts(dropna=False)
            print(counts)
            print("-"*50)
            
if __name__ == "__main__":
    main()
