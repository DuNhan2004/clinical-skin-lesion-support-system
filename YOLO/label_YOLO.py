import glob
import os

import cv2
from tqdm import tqdm  # pip install tqdm

# --- CONFIGURATION ---
MASK_DIR = "/media/dunhan/Extreme SSD/pre-thesis/data/2018/task1-2/test/ISIC2018_Task1_Test_GroundTruth"  # Folder containing masks
LABEL_OUTPUT_DIR = "/media/dunhan/Extreme SSD/pre-thesis/data/2018/task1-2/test/ISIC2018_Task1_Test_YOLO_Label"  # Where to save YOLO .txt files
CLASS_ID = 0  # 0 for single class (Lesion)

# Ensure output directory exists
os.makedirs(LABEL_OUTPUT_DIR, exist_ok=True)

# Get all mask files (Adjust extension if your masks are .jpg or .bmp)
# Pattern matches files ending in '_segmentation.png' based on your example
mask_files = glob.glob(os.path.join(MASK_DIR, "*_segmentation.png"))

print(f"Found {len(mask_files)} masks. Starting conversion process...")
print("-" * 50)

# Loop through each mask file
for mask_path in tqdm(mask_files, desc="Processing"):
    # 1. Prepare Output Filename
    # Input example:  ISIC_0000000_segmentation.png
    # Output example: ISIC_0000000.txt (Must match the Image filename exactly)
    filename = os.path.basename(mask_path)

    # Remove '_segmentation.png' suffix to get the base ID
    # CRITICAL: Ensure this replacement logic matches your actual filenames
    txt_filename = filename.replace("_segmentation.png", ".txt")
    output_path = os.path.join(LABEL_OUTPUT_DIR, txt_filename)

    # 2. Read the mask in Grayscale (0 = Black/Background, 255 = White/Lesion)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    # Check if image loaded successfully
    if mask is None:
        print(f"[ERROR] Could not read file: {mask_path}")
        continue

    # Get Image Dimensions (Height, Width)
    h_img, w_img = mask.shape

    # 3. Find Contours
    # RETR_EXTERNAL: Retrieves only the extreme outer contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # --- HANDLING NEGATIVE SAMPLES (EMPTY MASKS) ---
    if not contours:
        # If no contours found, it's a healthy skin image (background only).
        # We create an EMPTY .txt file. YOLOv8 interprets this as "no object".
        with open(output_path, "w") as f:
            pass
        continue  # Move to the next file

    # 4. Find the largest contour (Main Lesion)
    # We assume the largest white area is the lesion to filter out small noise artifacts.
    c = max(contours, key=cv2.contourArea)

    # 5. Get Bounding Box (Pixels)
    # x, y is top-left corner
    x, y, w, h = cv2.boundingRect(c)

    # 6. Convert to YOLO Normalized Coordinates
    # Formula: center_x, center_y, width, height (all normalized 0.0-1.0)
    x_center = (x + (w / 2)) / w_img
    y_center = (y + (h / 2)) / h_img
    w_norm = w / w_img
    h_norm = h / h_img

    # 7. Write to file
    with open(output_path, "w") as f:
        # Format: class_id x_center y_center width height
        f.write(f"{CLASS_ID} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

print("-" * 50)
print("Conversion complete!")
print(f"Labels saved to: {os.path.abspath(LABEL_OUTPUT_DIR)}")
