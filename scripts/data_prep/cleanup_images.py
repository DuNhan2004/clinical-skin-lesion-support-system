import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import pandas as pd
from tqdm import tqdm

def main():
    img_dir = r"E:\pre-thesis\data\2019\derm12345\images_cropped"
    csv_path = r"E:\pre-thesis\data\2019\derm12345\images_cropped\derm12345_labels.csv"
    
    if not os.path.exists(img_dir):
        print(f"Directory not found: {img_dir}")
        return
        
    if not os.path.exists(csv_path):
        print(f"CSV not found: {csv_path}")
        return
        
    print("Loading CSV...")
    df = pd.read_csv(csv_path)
    
    if 'NV' not in df.columns:
        print("Error: 'NV' column not found in CSV.")
        return
        
    # Set of all image IDs in CSV
    csv_image_ids = set(df['image'].astype(str).tolist())
    
    # Set of image IDs that belong to NV class
    nv_image_ids = set(df[df['NV'] == 1.0]['image'].astype(str).tolist())
    
    print(f"Total entries in CSV: {len(csv_image_ids)}")
    print(f"Total NV class entries to remove: {len(nv_image_ids)}")
    
    removed_not_in_csv = 0
    removed_nv_class = 0
    kept = 0
    
    image_files = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    print(f"\nFound {len(image_files)} .jpg files in directory. Starting cleanup...")
    
    for filename in tqdm(image_files):
        # Extract image ID by removing extension
        image_id = os.path.splitext(filename)[0]
        filepath = os.path.join(img_dir, filename)
        
        if image_id not in csv_image_ids:
            # 1. Image not in CSV -> Delete
            os.remove(filepath)
            removed_not_in_csv += 1
        elif image_id in nv_image_ids:
            # 2. Image is in NV class -> Delete
            os.remove(filepath)
            removed_nv_class += 1
        else:
            # Keep
            kept += 1
            
    print("\n" + "="*40)
    print("Cleanup Complete!")
    print(f"Removed (Not in CSV): {removed_not_in_csv} images")
    print(f"Removed (NV Class):   {removed_nv_class} images")
    print(f"Kept (Other Classes): {kept} images")
    print("="*40)

if __name__ == "__main__":
    main()
