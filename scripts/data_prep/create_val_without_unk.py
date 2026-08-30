import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import shutil

import pandas as pd
from tqdm import tqdm


def create_val_filtered():
    # ==========================================
    # 1. PATH CONFIGURATION
    # ==========================================
    base_dir = r"E:\pre-thesis\data\2019\dataset_33545_2587_8238_UNK_cropped"
    source_dir = os.path.join(base_dir, "val")

    # Rename destination directory to reflect filtering of UNK and NV
    dest_dir = os.path.join(base_dir, "val_filtered_UNK_NV")

    os.makedirs(dest_dir, exist_ok=True)

    source_csv = os.path.join(source_dir, "val.csv")
    source_meta = os.path.join(source_dir, "val_metadata.csv")

    dest_csv = os.path.join(dest_dir, "val.csv")
    dest_meta = os.path.join(dest_dir, "val_metadata.csv")

    print(f" Reading data from: {source_dir}")

    # ==========================================
    # 2. PROCESS CSV FILE
    # ==========================================
    df_val = pd.read_csv(source_csv)
    df_meta = pd.read_csv(source_meta)

    # STEP 2.1: COMPLETELY FILTER OUT UNK CLASS
    df_val_no_unk = df_val[df_val["UNK"] == 0.0].copy()

    # STEP 2.2: REDUCE 40% OF NV CLASS (Seed = 42)
    # Separate sets with and without NV
    df_nv = df_val_no_unk[df_val_no_unk["NV"] == 1.0]
    df_other_classes = df_val_no_unk[df_val_no_unk["NV"] == 0.0]

    nv_original_count = len(df_nv)

    # Keep 60% of NV class data (i.e., remove 40%)
    df_nv_kept = df_nv.sample(frac=0.6, random_state=42)
    nv_kept_count = len(df_nv_kept)

    print(
        f" NV Class: Originally {nv_original_count} images -> Kept {nv_kept_count} images (Removed {nv_original_count - nv_kept_count} images)."
    )

    # Combine filtered data (other classes + reduced NV class)
    df_val_final = pd.concat([df_other_classes, df_nv_kept])

    # (Optional) Shuffle row order so NV is not pushed to the end
    df_val_final = df_val_final.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Get final image ID list
    valid_image_ids = df_val_final["image"].tolist()

    # STEP 2.3: SYNC METADATA
    df_meta_final = df_meta[df_meta["image"].isin(valid_image_ids)].copy()

    # Save CSV
    df_val_final.to_csv(dest_csv, index=False)
    df_meta_final.to_csv(dest_meta, index=False)

    print(
        f" CSV processed. Total original images: {len(df_val)} | Total final images: {len(df_val_final)}"
    )

    # ==========================================
    # 3. COPY IMAGES TO NEW DIRECTORY
    # ==========================================
    print(f" Copying {len(valid_image_ids)} images to directory {dest_dir}...")

    missing_images = []

    for img_id in tqdm(valid_image_ids, desc="Copying images"):
        img_name = f"{img_id}.jpg"
        src_img_path = os.path.join(source_dir, img_name)
        dst_img_path = os.path.join(dest_dir, img_name)

        if os.path.exists(src_img_path):
            shutil.copy2(src_img_path, dst_img_path)
        else:
            missing_images.append(img_name)

    if missing_images:
        print(
            f"\n Warning: Not found {len(missing_images)} images in source directory. Example: {missing_images[:5]}"
        )
    else:
        print("\n Data filtering process completed!")


if __name__ == "__main__":
    create_val_filtered()
