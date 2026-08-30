import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import shutil
from pathlib import Path

import albumentations as A
import cv2
import pandas as pd
from tqdm import tqdm

# Call core function directly from pipeline.py
from pipeline import Config, process_and_smart_resize

# ==========================================
# OFFLINE PIPELINE CONFIGURATION
# ==========================================
MINORITY_CLASSES = ["DF", "VASC", "SCC", "AK", "UNK"]
AUG_COUNT = 5  # Number of additional images generated for each minority class image
NV_KEEP_RATIO = 0.60  # Ratio of NV class to keep

# SOURCE directory and TEMPORARY WORKING DIRECTORY
INPUT_BASE = r"E:\pre-thesis\data\2019\dataset_25165_2547_8238_UNK_cropped"
FINAL_DIR_PATH = r"E:\pre-thesis\data\2019"
TEMP_OUTPUT_BASE = os.path.join(FINAL_DIR_PATH, "dataset_processing_temp")

# Augmentation script
AUG_PIPELINE = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05), rotate=[-20, 20], p=1.0),
    ]
)


def create_offline_dataset():
    # Initialize auto counter
    split_counts = {"train": 0, "val": 0, "test": 0}

    for split in ["train", "val", "test"]:
        in_dir = Path(INPUT_BASE) / split
        out_dir = Path(TEMP_OUTPUT_BASE) / split
        out_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(in_dir / f"{split}.csv")
        df_meta = (
            pd.read_csv(in_dir / f"{split}_metadata.csv")
            if (in_dir / f"{split}_metadata.csv").exists()
            else None
        )

        new_rows = []
        new_meta_rows = []

        # 1. DATA BALANCING (Only applied to Train)
        if split == "train" and "NV" in df.columns:
            df_nv = df[df["NV"] == 1.0]
            df_others = df[df["NV"] == 0.0]

            nv_keep_count = int(len(df_nv) * NV_KEEP_RATIO)
            df_nv_sampled = df_nv.sample(n=nv_keep_count, random_state=42)
            df_to_process = pd.concat([df_others, df_nv_sampled])
            print(
                f"Reduced NV class in Train set to {NV_KEEP_RATIO * 100}% ({nv_keep_count} images)"
            )
        else:
            df_to_process = df

        print(f"\nProcessing set: {split.upper()}")
        for _, row in tqdm(df_to_process.iterrows(), total=len(df_to_process)):
            img_id = row["image"]
            img_path = in_dir / f"{img_id}.jpg"

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # --- 2. PROCESS BORDER FOR ORIGINAL IMAGE ---
            processed_orig = process_and_smart_resize(img_rgb, target_size=Config.IMG_SIZE)
            cv2.imwrite(
                str(out_dir / f"{img_id}.jpg"), cv2.cvtColor(processed_orig, cv2.COLOR_RGB2BGR)
            )

            new_rows.append(row.to_dict())
            if df_meta is not None:
                new_meta_rows.append(df_meta[df_meta["image"] == img_id].iloc[0].to_dict())

            # --- 3. AUGMENTATION FOR MINORITY CLASS (Train set only) ---
            if split == "train":
                label = row[[col for col in df.columns if col != "image"]].idxmax()

                if label in MINORITY_CLASSES:
                    for i in range(1, AUG_COUNT + 1):
                        aug_id = f"{img_id}_aug_{i}"

                        augmented = AUG_PIPELINE(image=img_rgb)["image"]
                        processed_aug = process_and_smart_resize(
                            augmented, target_size=Config.IMG_SIZE
                        )

                        cv2.imwrite(
                            str(out_dir / f"{aug_id}.jpg"),
                            cv2.cvtColor(processed_aug, cv2.COLOR_RGB2BGR),
                        )

                        aug_row = row.to_dict()
                        aug_row["image"] = aug_id
                        new_rows.append(aug_row)

                        if df_meta is not None:
                            aug_meta_row = df_meta[df_meta["image"] == img_id].iloc[0].to_dict()
                            aug_meta_row["image"] = aug_id
                            new_meta_rows.append(aug_meta_row)

        # 4. SAVE NEW CSV FILE
        pd.DataFrame(new_rows).to_csv(out_dir / f"{split}.csv", index=False)
        if df_meta is not None:
            pd.DataFrame(new_meta_rows).to_csv(out_dir / f"{split}_metadata.csv", index=False)

        # 5. RECORD NUMBER OF IMAGES OF CURRENT SET
        split_counts[split] = len(new_rows)

    # ==========================================
    # FINAL STEP: RENAME FOLDER BASED ON ACTUAL COUNT
    # ==========================================
    final_folder_name = (
        f"dataset_{split_counts['train']}_{split_counts['val']}_{split_counts['test']}_UNK_cropped"
    )
    final_output_path = os.path.join(FINAL_DIR_PATH, final_folder_name)

    # If destination folder already exists from previous runs, delete it to avoid conflicts
    if os.path.exists(final_output_path):
        shutil.rmtree(final_output_path)

    # Rename from 'dataset_processing_temp' to official name
    os.rename(TEMP_OUTPUT_BASE, final_output_path)

    print(f"\nAll done! Offline data has been saved at:\n {final_output_path}")


if __name__ == "__main__":
    create_offline_dataset()
