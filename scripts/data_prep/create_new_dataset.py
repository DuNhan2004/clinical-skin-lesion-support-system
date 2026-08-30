import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import shutil

import pandas as pd
from preprocess_metadata import preprocess_metadata
from tqdm import tqdm


def main():
    old_dataset_dir = r"E:\pre-thesis\data\2019\dataset_33785_2547_8238_UNK_cropped"

    print(f"Reading dataset from: {old_dataset_dir}")

    # Load old CSVs
    train_csv = pd.read_csv(os.path.join(old_dataset_dir, "train", "train.csv"))
    train_meta = pd.read_csv(os.path.join(old_dataset_dir, "train", "train_metadata.csv"))

    val_csv = pd.read_csv(os.path.join(old_dataset_dir, "val", "val.csv"))
    val_meta = pd.read_csv(os.path.join(old_dataset_dir, "val", "val_metadata.csv"))

    test_csv = pd.read_csv(os.path.join(old_dataset_dir, "test", "test.csv"))

    print("Filtering UNK from train and moving to val...")

    # Identify UNK in train
    train_unk_images = train_csv[train_csv["UNK"] == 1.0]["image"]
    train_no_unk_images = train_csv[train_csv["UNK"] == 0.0]["image"]

    # Filter out augmented UNK images (ones containing '_aug_')
    train_unk_clean_images = train_unk_images[~train_unk_images.str.contains("_aug_")]

    print(f"Found {len(train_unk_images)} UNK images in train.")
    print(
        f"After removing augmentations, keeping {len(train_unk_clean_images)} original UNK images."
    )

    # Create new DataFrames based on the image lists
    new_train_csv = train_csv[train_csv["image"].isin(train_no_unk_images)].copy()
    new_train_meta = train_meta[train_meta["image"].isin(train_no_unk_images)].copy()

    train_unk_clean_csv = train_csv[train_csv["image"].isin(train_unk_clean_images)].copy()
    train_unk_clean_meta = train_meta[train_meta["image"].isin(train_unk_clean_images)].copy()

    # Append the clean UNK images to Val
    new_val_csv = pd.concat([val_csv, train_unk_clean_csv], ignore_index=True)
    new_val_meta = pd.concat([val_meta, train_unk_clean_meta], ignore_index=True)

    # Test remains the same
    new_test_csv = test_csv

    # Calculate counts to format the directory name
    num_train = len(new_train_csv)
    num_val = len(new_val_csv)
    num_test = len(new_test_csv)

    new_dataset_name = f"dataset_{num_train}_{num_val}_{num_test}_UNK_cropped"
    new_dataset_dir = os.path.join(r"E:\pre-thesis\data\2019", new_dataset_name)

    print(f"\nTarget Directory: {new_dataset_dir}")
    os.makedirs(new_dataset_dir, exist_ok=True)

    splits = [
        (
            "train",
            new_train_csv,
            new_train_meta,
            old_dataset_dir,
            [(new_train_csv["image"].tolist(), os.path.join(old_dataset_dir, "train"))],
        ),
        (
            "val",
            new_val_csv,
            new_val_meta,
            old_dataset_dir,
            [
                (val_csv["image"].tolist(), os.path.join(old_dataset_dir, "val")),
                (train_unk_clean_csv["image"].tolist(), os.path.join(old_dataset_dir, "train")),
            ],
        ),
        (
            "test",
            new_test_csv,
            None,
            old_dataset_dir,
            [(new_test_csv["image"].tolist(), os.path.join(old_dataset_dir, "test"))],
        ),
    ]

    for split_name, split_csv, split_meta, old_dir_base, img_sources in splits:
        print(f"\n--- Processing {split_name} split ---")
        target_dir = os.path.join(new_dataset_dir, split_name)
        os.makedirs(target_dir, exist_ok=True)

        # Save CSVs
        split_csv.to_csv(os.path.join(target_dir, f"{split_name}.csv"), index=False)

        if split_meta is not None:
            meta_path = os.path.join(target_dir, f"{split_name}_metadata.csv")
            split_meta.to_csv(meta_path, index=False)

            # Create encoded metadata
            print(f"Encoding metadata for {split_name}...")
            encoded_path = os.path.join(target_dir, f"{split_name}_metadata_encoded.csv")
            preprocess_metadata(csv_path=meta_path, output_csv=encoded_path)
        else:
            # For test, we just copy test_metadata and test_metadata_encoded if they exist
            test_old_dir = os.path.join(old_dir_base, "test")
            for f in os.listdir(test_old_dir):
                if f.endswith(".csv"):
                    shutil.copy2(os.path.join(test_old_dir, f), os.path.join(target_dir, f))

        # Copy Images
        print(f"Copying {len(split_csv)} images for {split_name}...")
        for img_list, source_dir in img_sources:
            for img_id in tqdm(img_list, desc=f"Copying from {os.path.basename(source_dir)}"):
                src_path = os.path.join(source_dir, f"{img_id}.jpg")
                dst_path = os.path.join(target_dir, f"{img_id}.jpg")
                if os.path.exists(src_path):
                    shutil.copy2(src_path, dst_path)
                else:
                    print(f"Warning: {src_path} not found!")

    print(f"\n New dataset created successfully at: {new_dataset_dir}")
    print(f"Final Sizes - Train: {num_train}, Val: {num_val}, Test: {num_test}")


if __name__ == "__main__":
    main()
