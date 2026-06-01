import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import random
import cv2
import numpy as np

def create_image_grid(image_dir, num_images=4, seed=36, output_path="grid_test.jpg"):
    random.seed(seed)
    
    # Collect all image paths
    valid_extensions = ('.jpg', '.jpeg', '.png')
    all_images = []
    for root, dirs, files in os.walk(image_dir):
        for f in files:
            if f.lower().endswith(valid_extensions):
                all_images.append(os.path.join(root, f))
                
    if len(all_images) < num_images:
        print(f"Not enough images found. Needed {num_images}, found {len(all_images)}.")
        return
        
    selected_images = random.sample(all_images, num_images)
    
    # Determine grid size
    grid_size = int(np.sqrt(num_images))
    if grid_size * grid_size != num_images:
        print("num_images should be a perfect square like 4 or 9.")
        return
        
    # Read images and resize to a common size, e.g., 640x640
    target_size = (640, 640)
    grid_rows = []
    
    idx = 0
    for i in range(grid_size):
        row_imgs = []
        for j in range(grid_size):
            img_path = selected_images[idx]
            idx += 1
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not read image {img_path}. Using black image instead.")
                img = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            else:
                img = cv2.resize(img, target_size)
            row_imgs.append(img)
        # Concatenate images horizontally to form a row
        row_concat = np.concatenate(row_imgs, axis=1)
        grid_rows.append(row_concat)
        
    # Concatenate rows vertically to form the final grid
    final_grid = np.concatenate(grid_rows, axis=0)
    cv2.imwrite(output_path, final_grid)
    print(f"Successfully created grid image: {output_path} with {num_images} images.")

if __name__ == "__main__":
    target_dir = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK/test"
    
    if os.path.exists(target_dir):
        # Create a 2x2 grid (4 images)
        create_image_grid(target_dir, num_images=4, seed=36, output_path="grid_test_4.jpg")
        
        # Create a 3x3 grid (9 images)
        create_image_grid(target_dir, num_images=9, seed=36, output_path="grid_test_9.jpg")
    else:
        print(f"Error: The directory {target_dir} does not exist.")
