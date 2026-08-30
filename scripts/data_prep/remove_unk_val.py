import os
import shutil

import pandas as pd
from tqdm import tqdm

base_dir = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_33785_2547_8238_UNK_cropped"
val_dir = os.path.join(base_dir, "val")
new_val_dir = os.path.join(base_dir, "val_without_UNK")

os.makedirs(new_val_dir, exist_ok=True)

# 1. Process val.csv
val_csv_path = os.path.join(val_dir, "val.csv")
df_val = pd.read_csv(val_csv_path)

# Filter out UNK == 1.0 (assuming UNK column exists and is 1 for UNK images)
if "UNK" in df_val.columns:
    df_val_filtered = df_val[df_val["UNK"] == 0.0].copy()
    print(f"Original val size: {len(df_val)}")
    print(f"Filtered val size: {len(df_val_filtered)}")
    df_val_filtered.to_csv(os.path.join(new_val_dir, "val.csv"), index=False)
else:
    print("No UNK column found in val.csv")
    df_val_filtered = df_val

# 2. Process val_metadata.csv
metadata_path = os.path.join(val_dir, "val_metadata.csv")
if os.path.exists(metadata_path):
    df_meta = pd.read_csv(metadata_path)
    valid_images = df_val_filtered["image"].tolist()
    df_meta_filtered = df_meta[df_meta["image"].isin(valid_images)].copy()
    df_meta_filtered.to_csv(os.path.join(new_val_dir, "val_metadata.csv"), index=False)
    print(f"Filtered metadata size: {len(df_meta_filtered)}")

# 3. Copy images
images_to_copy = df_val_filtered["image"].tolist()
print("Copying images...")
for img_name in tqdm(images_to_copy):
    src = os.path.join(val_dir, f"{img_name}.jpg")
    dst = os.path.join(new_val_dir, f"{img_name}.jpg")
    if os.path.exists(src):
        shutil.copy2(src, dst)
    else:
        print(f"Warning: {src} not found!")

print("Done!")
