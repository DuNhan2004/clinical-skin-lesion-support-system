import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from pathlib import Path

import pandas as pd

# --- PATH CONFIGURATION ---
BASE_DIR = Path(r"E:\pre-thesis\data\2019\dataset_22798_2533_8238_UNK_cropped")
META_PATH = Path(r"C:\Users\DuNhan\Downloads\ISIC_2019_Training_Metadata.csv")


def split_metadata():
    print("Reading and preprocessing metadata file...")
    df_meta = pd.read_csv(META_PATH)

    # Remove '_downsampled' suffix in 'image' column to sync key when merging
    df_meta["image"] = df_meta["image"].str.replace("_downsampled", "", regex=False)

    for split in ["train", "val"]:
        split_csv_path = BASE_DIR / split / f"{split}.csv"
        out_path = BASE_DIR / split / f"{split}_metadata.csv"

        if not split_csv_path.exists():
            print(f"Not found {split_csv_path}")
            continue

        # Delete old metadata file if it exists to avoid junk/duplicates
        if out_path.exists():
            try:
                os.remove(out_path)
                print(f"Cleaned up old file: {out_path.name}")
            except Exception as e:
                print(f"Error deleting file {out_path.name}: {e}")

        df_split = pd.read_csv(split_csv_path)
        img_col = "image" if "image" in df_split.columns else df_split.columns[0]

        # Merge to get metadata (use inner join because strings perfectly match now)
        df_split_meta = pd.merge(
            df_split[[img_col]], df_meta, left_on=img_col, right_on="image", how="inner"
        )

        # Remove lesion_id column if exists
        if "lesion_id" in df_split_meta.columns:
            df_split_meta = df_split_meta.drop(columns=["lesion_id"])

        # Save new file
        df_split_meta.to_csv(out_path, index=False)
        print(f"Created new file: {out_path} ({len(df_split_meta)} lines - lesion_id removed)")


if __name__ == "__main__":
    split_metadata()
