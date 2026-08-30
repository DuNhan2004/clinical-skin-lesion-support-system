import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import shutil
from pathlib import Path

import pandas as pd

# --- PATH CONFIGURATION ---
BASE_DIR = Path(r"E:\pre-thesis\data\2019\dataset_22798_2533_8238_UNK_cropped")
SAMPLE_DIR = BASE_DIR.parent / "sample_dataset"
META_PATH = Path(
    r"C:\Users\DuNhan\Downloads\ISIC_2019_Training_Metadata.csv"
)  # Add metadata path


def create_sample_dataset():
    print(f"\n Creating sample dataset at {SAMPLE_DIR}...")
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # Read and preprocess original metadata (remove _downsampled)
    print(" Preparing original metadata...")
    df_meta_master = pd.read_csv(META_PATH)
    df_meta_master["image"] = df_meta_master["image"].str.replace("_downsampled", "", regex=False)

    # Define classes for each split
    classes_8 = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    classes_9 = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]

    # Configure sampling amount for each split
    configs = {
        "train": {"classes": classes_8, "n_per_class": 10},  # 8 classes * 10 = 80 images
        "val": {"classes": classes_8, "n_per_class": 2},  # 8 classes * 2 = 16 images
        "test": {"classes": classes_9, "n_per_class": 2},  # 9 classes * 2 = 18 images
    }

    for split, config in configs.items():
        split_in_dir = BASE_DIR / split
        split_out_dir = SAMPLE_DIR / split
        split_out_dir.mkdir(parents=True, exist_ok=True)

        csv_path = split_in_dir / f"{split}.csv"
        if not csv_path.exists():
            print(f" Not found {csv_path}. Skipping split {split}.")
            continue

        df = pd.read_csv(csv_path)
        img_col = "image" if "image" in df.columns else df.columns[0]

        sampled_dfs = []

        # Sample based on each One-Hot column
        for cls in config["classes"]:
            if cls in df.columns:
                # Filter rows belonging to the current class
                df_cls = df[df[cls] == 1.0]
                if not df_cls.empty:
                    n_samples = min(len(df_cls), config["n_per_class"])
                    sampled_dfs.append(df_cls.sample(n=n_samples, random_state=42))

        # Combine sampled data
        if sampled_dfs:
            sampled_df = pd.concat(sampled_dfs).reset_index(drop=True)
            # Shuffle
            sampled_df = sampled_df.sample(frac=1, random_state=42).reset_index(drop=True)

            # Copy image files and count successes
            count_copied = 0
            for img_name in sampled_df[img_col]:
                src = split_in_dir / f"{img_name}.jpg"  # Fixed to .jpg
                dst = split_out_dir / f"{img_name}.jpg"
                if src.exists():
                    shutil.copy2(src, dst)
                    count_copied += 1

            # Save One-Hot CSV file
            sampled_df.to_csv(split_out_dir / f"{split}.csv", index=False)

            # --- CREATE AND SAVE METADATA FOR SAMPLE ---
            # Use how='left' to ensure no row is dropped, even if test set has no metadata
            df_sample_meta = pd.merge(
                sampled_df[[img_col]], df_meta_master, left_on=img_col, right_on="image", how="left"
            )

            # Remove lesion_id column if exists
            if "lesion_id" in df_sample_meta.columns:
                df_sample_meta = df_sample_meta.drop(columns=["lesion_id"])

            out_meta_path = split_out_dir / f"{split}_metadata.csv"
            df_sample_meta.to_csv(out_meta_path, index=False)

            print(
                f" Sample {split}: Copied {count_copied} images, created {split}.csv and {split}_metadata.csv ({len(sampled_df)} rows)."
            )
        else:
            print(f" Split {split} has no data to sample.")


if __name__ == "__main__":
    create_sample_dataset()
