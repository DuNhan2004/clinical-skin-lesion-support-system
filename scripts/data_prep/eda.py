import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pandas as pd


def main():
    print("Loading datasets...")
    # Load the datasets
    try:
        df_derm = pd.read_csv(
            "/home/dunhan/PycharmProjects/Thesis/data/csv/derm12345.csv", low_memory=False
        )
        df_train = pd.read_csv(
            "/home/dunhan/PycharmProjects/Thesis/data/csv/ISIC_2019_Training_GroundTruth.csv",
            low_memory=False,
        )
        df_test = pd.read_csv(
            "/home/dunhan/PycharmProjects/Thesis/data/csv/ISIC_2019_Test_GroundTruth.csv",
            low_memory=False,
        )
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    print(f"Original derm12345.csv shape: {df_derm.shape}")

    print("\nNull counts per column:")
    print(df_derm.isnull().sum())

    # 1. Rename 'isic_id' to 'image'
    if "isic_id" in df_derm.columns:
        df_derm.rename(columns={"isic_id": "image"}, inplace=True)
        print("Renamed 'isic_id' to 'image'.")
    else:
        print("'isic_id' column not found in derm12345.csv.")

    # Print unique values for specified columns before dropping any
    print("\nUnique values for specified columns:")
    cols_to_check = ["anatom_site_general", "diagnosis_3"]
    for col in cols_to_check:
        if col in df_derm.columns:
            unique_vals = df_derm[col].dropna().unique()
            print(f"- {col} (Count: {len(unique_vals)}): {list(unique_vals)}")
        else:
            print(f"- {col}: Column not found in derm12345.csv")

    # 2. Remove specified columns
    cols_to_remove = [
        "attribution",
        "copyright_license",
        "anatom_site_special",
        "diagnosis_1",
        "diagnosis_2",
        "diagnosis_4",
        "diagnosis_5",
        "diagnosis_confirm_type",
        "image_type",
        "melanocytic",
        "patient_id",
    ]

    cols_dropped = [col for col in cols_to_remove if col in df_derm.columns]
    df_derm.drop(columns=cols_dropped, inplace=True)
    print(f"Removed columns: {cols_dropped}")

    cols_not_found = [col for col in cols_to_remove if col not in cols_dropped]
    if cols_not_found:
        print(f"Columns not found and skipped: {cols_not_found}")

    # Drop rows with null values in diagnosis_2 and diagnosis_3
    df_derm.dropna(subset=["diagnosis_3"], inplace=True)
    print("Dropped rows with null values in 'diagnosis_2' or 'diagnosis_3'.")

    print(f"Processed derm12345.csv shape: {df_derm.shape}")
    # Save the processed csv
    output_filename = "processed_derm12345.csv"
    df_derm.to_csv(output_filename, index=False)
    print(f"Saved processed data to {output_filename}")

    # 3. Check for overlapping IDs (images)
    print("\nChecking for overlapping IDs...")
    derm_images = set(df_derm["image"].dropna().astype(str))

    if "image" in df_train.columns:
        train_images = set(df_train["image"].dropna().astype(str))
        overlap_train = derm_images.intersection(train_images)
        print(f"Overlap with ISIC_2019_Training_GroundTruth.csv: {len(overlap_train)} images")
        if len(overlap_train) > 0:
            print(f"Sample overlapping images (Train): {list(overlap_train)[:5]}")
    else:
        print("'image' column not found in ISIC_2019_Training_GroundTruth.csv.")

    if "image" in df_test.columns:
        test_images = set(df_test["image"].dropna().astype(str))
        overlap_test = derm_images.intersection(test_images)
        print(f"Overlap with ISIC_2019_Test_GroundTruth.csv: {len(overlap_test)} images")
        if len(overlap_test) > 0:
            print(f"Sample overlapping images (Test): {list(overlap_test)[:5]}")
    else:
        print("'image' column not found in ISIC_2019_Test_GroundTruth.csv.")

    overlap_both = overlap_train.union(overlap_test)
    print(f"\nTotal unique overlaps with ISIC 2019 (Train + Test): {len(overlap_both)}")


if __name__ == "__main__":
    main()
