import os
import shutil
import cv2
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

# --- CONFIGURATION ---
# Path to your existing ViT dataset (the one setup_data_vit.py created)
SOURCE_ROOT = r"E:\pre-thesis\data\2019\derm12345\images"

# Path where the NEW cropped dataset will be saved
DEST_ROOT = r"E:\pre-thesis\data\2019\derm12345\images_cropped"

# Path to your trained YOLO model
MODEL_PATH = fr'C:\Users\DuNhan\PycharmProjects\ContrastiveModel\runs\detect\runs\isic_final\lesion_model_12_gpu-3\weights\best.pt'

# Settings
PADDING = 0.05  # Add 10% context around the lesion
CONF_THRESHOLD = 0.25  # Minimum confidence to accept a detection
DEVICE = 0  # <--- Changed to GPU for speed


def clamp(value, min_val, max_val):
    """Ensures coordinates stay within image boundaries."""
    return max(min_val, min(value, max_val))


def crop_and_save(model, img_path, save_path):
    """
    Runs YOLO inference and saves the cropped image.
    If no detection, saves the original resized image.
    """
    # Load image using OpenCV
    img = cv2.imread(img_path)
    if img is None:
        return False

    h, w, _ = img.shape

    # Run Inference
    results = model.predict(img, conf=CONF_THRESHOLD, verbose=False, device=DEVICE)

    # Check if any detection found
    if len(results[0].boxes) > 0:
        # Get the box with the highest confidence
        best_box = results[0].boxes[0]
        x1, y1, x2, y2 = best_box.xyxy[0].tolist()

        # Calculate Padding
        box_w = x2 - x1
        box_h = y2 - y1
        pad_x = box_w * PADDING
        pad_y = box_h * PADDING

        # Apply Padding & Clamp to image size
        crop_x1 = int(clamp(x1 - pad_x, 0, w))
        crop_y1 = int(clamp(y1 - pad_y, 0, h))
        crop_x2 = int(clamp(x2 + pad_x, 0, w))
        crop_y2 = int(clamp(y2 + pad_y, 0, h))

        # Perform Crop
        cropped_img = img[crop_y1:crop_y2, crop_x1:crop_x2]

        # Safety check: if crop is empty (rare), use original
        if cropped_img.size == 0:
            final_img = img
        else:
            final_img = cropped_img
    else:
        # Fallback: No lesion detected -> Use original image
        final_img = img

    # Save to destination
    cv2.imwrite(save_path, final_img)
    return True


def main():
    print(f"--- YOLO Pre-processing (Cropping) ---")
    print(f"Model: {MODEL_PATH}")
    print(f"Source: {SOURCE_ROOT}")
    print(f"Destination: {DEST_ROOT}")

    # 1. Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        return

    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # 2. Process single folder
    print(f"\nProcessing images from {SOURCE_ROOT}...")

    if not os.path.exists(SOURCE_ROOT):
        print(f"Error: Source folder not found at {SOURCE_ROOT}")
        return

    # Create destination directory
    os.makedirs(DEST_ROOT, exist_ok=True)

    # Get list of images
    image_files = [f for f in os.listdir(SOURCE_ROOT) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if len(image_files) == 0:
        print("No images found in the source directory.")
        return

    for img_file in tqdm(image_files, desc="Cropping Images"):
        src_path = os.path.join(SOURCE_ROOT, img_file)
        dest_path = os.path.join(DEST_ROOT, img_file)

        crop_and_save(model, src_path, dest_path)

    print("\n" + "=" * 40)
    print(f"Preprocessing Complete!")
    print(f"New Cropped Dataset is ready at: {DEST_ROOT}")


if __name__ == "__main__":
    main()