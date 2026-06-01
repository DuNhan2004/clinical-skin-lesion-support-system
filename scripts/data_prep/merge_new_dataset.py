import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import shutil
import pandas as pd
import numpy as np

def main():
    # Define paths
    base_dir = r"E:\pre-thesis\data\2019"
    old_dataset_dir = os.path.join(base_dir, "dataset_22798_2533_8238_UNK_cropped")
    new_data_dir = os.path.join(base_dir, "derm12345", "images_cropped")
    
    # Load old dataset CSVs
    train_labels = pd.read_csv(os.path.join(old_dataset_dir, "train", "train.csv"))
    train_meta_enc = pd.read_csv(os.path.join(old_dataset_dir, "train", "train_metadata_encoded.csv"))
    
    val_labels = pd.read_csv(os.path.join(old_dataset_dir, "val", "val.csv"))
    val_meta_enc = pd.read_csv(os.path.join(old_dataset_dir, "val", "val_metadata_encoded.csv"))
    
    test_labels = pd.read_csv(os.path.join(old_dataset_dir, "test", "test.csv"))
    test_meta_enc = pd.read_csv(os.path.join(old_dataset_dir, "test", "test_metadata_encoded.csv"))
    
    # Load new data CSVs
    new_labels = pd.read_csv(os.path.join(new_data_dir, "derm12345_labels.csv"))
    new_meta_enc = pd.read_csv(os.path.join(new_data_dir, "derm12345_metadata_encoded.csv"))
    
    # Identify 14 UNK images for val
    unk_images = new_labels[new_labels['UNK'] == 1.0].sample(n=14, random_state=42)
    unk_image_ids = unk_images['image'].tolist()
    
    # Split new data into val and train
    new_val_labels = unk_images
    new_train_labels = new_labels[~new_labels['image'].isin(unk_image_ids)]
    
    new_val_meta_enc = new_meta_enc[new_meta_enc['image'].isin(unk_image_ids)]
    new_train_meta_enc = new_meta_enc[~new_meta_enc['image'].isin(unk_image_ids)]
    
    # Combine with old datasets
    final_train_labels = pd.concat([train_labels, new_train_labels], ignore_index=True)
    final_train_meta_enc = pd.concat([train_meta_enc, new_train_meta_enc], ignore_index=True)
    
    final_val_labels = pd.concat([val_labels, new_val_labels], ignore_index=True)
    final_val_meta_enc = pd.concat([val_meta_enc, new_val_meta_enc], ignore_index=True)
    
    final_test_labels = test_labels
    final_test_meta_enc = test_meta_enc
    
    num_train = len(final_train_labels)
    num_val = len(final_val_labels)
    num_test = len(final_test_labels)
    
    print(f"New counts: Train={num_train}, Val={num_val}, Test={num_test}")
    
    # Create new dataset directory
    new_dataset_name = f"dataset_{num_train}_{num_val}_{num_test}_UNK_cropped"
    new_dataset_dir = os.path.join(base_dir, new_dataset_name)
    
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(new_dataset_dir, split), exist_ok=True)
        
    print("Copying old dataset files...")
    for split in ['train', 'val', 'test']:
        old_split_dir = os.path.join(old_dataset_dir, split)
        new_split_dir = os.path.join(new_dataset_dir, split)
        
        # We only copy images
        images = [f for f in os.listdir(old_split_dir) if f.endswith('.jpg')]
        for i, img in enumerate(images):
            shutil.copy2(os.path.join(old_split_dir, img), os.path.join(new_split_dir, img))
            if (i+1) % 5000 == 0:
                print(f"  Copied {i+1} old {split} images...")
                
    print("Copying new dataset files...")
    # Copy new train images
    for i, img_id in enumerate(new_train_labels['image']):
        img_name = f"{img_id}.jpg"
        src = os.path.join(new_data_dir, img_name)
        dst = os.path.join(new_dataset_dir, "train", img_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
        else:
            print(f"Warning: {img_name} not found in {new_data_dir}")
            
    # Copy new val images
    for i, img_id in enumerate(new_val_labels['image']):
        img_name = f"{img_id}.jpg"
        src = os.path.join(new_data_dir, img_name)
        dst = os.path.join(new_dataset_dir, "val", img_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
        else:
            print(f"Warning: {img_name} not found in {new_data_dir}")
            
    print("Saving updated CSVs...")
    final_train_labels.to_csv(os.path.join(new_dataset_dir, "train", "train.csv"), index=False)
    final_train_meta_enc.to_csv(os.path.join(new_dataset_dir, "train", "train_metadata_encoded.csv"), index=False)
    
    final_val_labels.to_csv(os.path.join(new_dataset_dir, "val", "val.csv"), index=False)
    final_val_meta_enc.to_csv(os.path.join(new_dataset_dir, "val", "val_metadata_encoded.csv"), index=False)
    
    final_test_labels.to_csv(os.path.join(new_dataset_dir, "test", "test.csv"), index=False)
    final_test_meta_enc.to_csv(os.path.join(new_dataset_dir, "test", "test_metadata_encoded.csv"), index=False)

    print("Checking if train_metadata.csv and val_metadata.csv exist to copy and update them as well")
    try:
        train_meta_orig = pd.read_csv(os.path.join(old_dataset_dir, "train", "train_metadata.csv"))
        val_meta_orig = pd.read_csv(os.path.join(old_dataset_dir, "val", "val_metadata.csv"))
        test_meta_orig = pd.read_csv(os.path.join(old_dataset_dir, "test", "test_metadata.csv"))
        
        new_meta_orig = pd.read_csv(os.path.join(new_data_dir, "derm12345_metadata.csv"))
        # Wait, is it derm12345_metadata.csv or images_cropped/derm12345_metadata.csv? Let's check both
        
        new_val_meta_orig = new_meta_orig[new_meta_orig['image'].isin(unk_image_ids)]
        new_train_meta_orig = new_meta_orig[~new_meta_orig['image'].isin(unk_image_ids)]
        
        final_train_meta_orig = pd.concat([train_meta_orig, new_train_meta_orig], ignore_index=True)
        final_val_meta_orig = pd.concat([val_meta_orig, new_val_meta_orig], ignore_index=True)
        
        final_train_meta_orig.to_csv(os.path.join(new_dataset_dir, "train", "train_metadata.csv"), index=False)
        final_val_meta_orig.to_csv(os.path.join(new_dataset_dir, "val", "val_metadata.csv"), index=False)
        test_meta_orig.to_csv(os.path.join(new_dataset_dir, "test", "test_metadata.csv"), index=False)
        print("Successfully updated un-encoded metadata files too.")
    except Exception as e:
        print(f"Could not process un-encoded metadata files: {e}")

    print("Done!")

if __name__ == "__main__":
    main()
