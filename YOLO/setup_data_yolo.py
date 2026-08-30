import glob
import os
import zipfile  # <--- Added for zipping

import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

# --- CONFIGURATION ---
BASE_PATH = r"E:\pre-thesis\data\2018\task1-2"
DEST_DIR = os.path.abspath("./yolo_dataset")
ZIP_NAME = "yolo_dataset.zip"  # Name of the output zip file

# Define the 5 specific attributes for Task 2
ATTRIBUTES = ["globules", "milia_like_cyst", "negative_network", "pigment_network", "streaks"]

# 1. PATHS DEFINITION
DIRS = {
    "train": {
        "imgs": os.path.join(BASE_PATH, "train/ISIC2018_Task1-2_Training_Input"),
        "lbls": os.path.join(BASE_PATH, "train/ISIC2018_Task1_Training_YOLO_Label"),
        "masks": os.path.join(BASE_PATH, "train/ISIC2018_Task1_Training_GroundTruth"),
        "attrs": os.path.join(BASE_PATH, "train/ISIC2018_Task2_Training_GroundTruth_v3"),
    },
    "val": {
        "imgs": os.path.join(BASE_PATH, "validate/ISIC2018_Task1-2_Validation_Input"),
        "lbls": os.path.join(BASE_PATH, "validate/ISIC2018_Task1_Validation_YOLO_Label"),
        "masks": os.path.join(BASE_PATH, "validate/ISIC2018_Task1_Validation_GroundTruth"),
        "attrs": os.path.join(BASE_PATH, "validate/ISIC2018_Task2_Validation_GroundTruth"),
    },
    "test": {
        "imgs": os.path.join(BASE_PATH, "test/ISIC2018_Task1-2_Test_Input"),
        "lbls": os.path.join(BASE_PATH, "test/ISIC2018_Task1_Test_YOLO_Label"),
        "masks": os.path.join(BASE_PATH, "test/ISIC2018_Task1_Test_GroundTruth"),
        "attrs": os.path.join(BASE_PATH, "test/ISIC2018_Task2_Test_GroundTruth"),
    },
}


def link_files(src_folder, dest_folder, file_extension):
    """Links files from source to destination."""
    if not os.path.exists(src_folder):
        print(f"Warning: Source folder not found: {src_folder}")
        return

    os.makedirs(dest_folder, exist_ok=True)

    files = []
    if isinstance(file_extension, list):
        for ext in file_extension:
            files.extend(glob.glob(os.path.join(src_folder, ext)))
    else:
        files = glob.glob(os.path.join(src_folder, file_extension))

    print(f"Linking {len(files)} files from {os.path.basename(src_folder)}...")

    # Using symlinks to save space
    for src_file in files:
        filename = os.path.basename(src_file)
        dest_file = os.path.join(dest_folder, filename)
        if os.path.exists(dest_file) or os.path.islink(dest_file):
            os.remove(dest_file)
        os.symlink(src_file, dest_file)


def create_attribute_csv(attr_dir, img_dir, output_csv_path):
    """
    Scans attribute masks to generate Multi-Label CSV.
    """
    print(f"Generating CSV for: {os.path.basename(attr_dir)}...")

    if not os.path.exists(attr_dir):
        print("   Attribute folder missing, skipping CSV generation.")
        return

    image_files = glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(
        os.path.join(img_dir, "*.jpeg")
    )
    image_ids = [os.path.splitext(os.path.basename(f))[0] for f in image_files]
    image_ids.sort()

    data = []

    for img_id in tqdm(image_ids, desc="Scanning Masks"):
        row = {"image": img_id}

        for attr in ATTRIBUTES:
            mask_name = f"{img_id}_attribute_{attr}.png"
            mask_path = os.path.join(attr_dir, mask_name)

            label = 0
            if os.path.exists(mask_path):
                try:
                    with Image.open(mask_path) as img:
                        extrema = img.getextrema()
                        if isinstance(extrema, tuple):
                            if extrema[1] > 0:
                                label = 1
                        elif extrema > 0:
                            label = 1
                except Exception as e:
                    print(f"Error reading {mask_path}: {e}")

            row[attr] = label

        data.append(row)

    df = pd.DataFrame(data)
    cols = ["image"] + ATTRIBUTES
    df = df[cols]
    df.to_csv(output_csv_path, index=False)
    print(f"Saved CSV: {output_csv_path} ({len(df)} rows)")


def zip_dataset(source_dir, output_filename):
    """
    Compresses the dataset folder into a zip file.
    Crucial: Dereferences symlinks to store actual file content.
    """
    print("-" * 40)
    print(f"Zipping dataset into {output_filename}...")

    # Use ZIP_DEFLATED for compression
    with zipfile.ZipFile(output_filename, "w", zipfile.ZIP_DEFLATED) as zipf:
        # Walk through the directory
        for root, dirs, files in os.walk(source_dir):
            for file in tqdm(files, desc=f"Zipping {os.path.basename(root)}", leave=False):
                file_path = os.path.join(root, file)

                # Create a relative path for the archive (e.g., train/images/IMG_01.jpg)
                # This removes the absolute path prefix
                arcname = os.path.relpath(file_path, os.path.dirname(source_dir))

                # Write file to zip. Note: Python's zipfile follows symlinks by default
                # effectively copying the real data into the zip.
                zipf.write(file_path, arcname)

    print(f"Zip created successfully: {os.path.abspath(output_filename)}")
    # Print size in GB
    size_gb = os.path.getsize(output_filename) / (1024 * 1024 * 1024)
    print(f"   File Size: {size_gb:.2f} GB")


def main():
    print("Setting up Full Dataset (Task 1 + Task 2)...")

    for split in ["train", "val", "test"]:
        print(f"\n--- Processing {split.upper()} ---")

        dest_imgs = os.path.join(DEST_DIR, split, "images")
        dest_lbls = os.path.join(DEST_DIR, split, "labels")
        dest_masks = os.path.join(DEST_DIR, split, "masks")
        dest_attrs = os.path.join(DEST_DIR, split, "attributes")

        link_files(DIRS[split]["imgs"], dest_imgs, ["*.jpg", "*.png", "*.jpeg"])
        link_files(DIRS[split]["lbls"], dest_lbls, "*.txt")
        link_files(DIRS[split]["masks"], dest_masks, "*.png")
        link_files(DIRS[split]["attrs"], dest_attrs, "*.png")

        csv_name = f"ISIC2018_Task2_{split}_GroundTruth.csv"
        csv_path = os.path.join(DEST_DIR, split, csv_name)
        create_attribute_csv(dest_attrs, dest_imgs, csv_path)

    # Generate basic yaml for YOLO
    yaml_content = {
        "path": DEST_DIR,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": ["lesion"],
    }

    yaml_path = os.path.join(DEST_DIR, "isic.yaml")  # Put yaml INSIDE the folder to be zipped
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print("-" * 40)
    print(f"Setup Complete! Data is ready in: {DEST_DIR}")

    # --- Create Zip for Kaggle ---
    # zip_dataset(DEST_DIR, ZIP_NAME)


if __name__ == "__main__":
    main()
