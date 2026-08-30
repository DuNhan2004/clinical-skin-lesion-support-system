import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def process_and_smart_resize(
    img_np,
    target_size=384,
    threshold=20,
    erosion_iters=9,
    blur_kernel=31,
    corner_size_ratio=0.05,
    corner_black_thresh=0.6,
):
    """
    Check black border (scope) by scanning 4 image corners.
    Avoid misidentifying black tumor in the middle of the image as scope border.
    """
    h_orig, w_orig = img_np.shape[:2]
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 1. Create rough mask to separate black background and skin area
    _, rough_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # 2. CHECK 4 CORNERS (CORNER CHECK)
    # Check area size at each corner (e.g.: 5% image size)
    ch = max(1, int(h_orig * corner_size_ratio))
    cw = max(1, int(w_orig * corner_size_ratio))

    # Crop 4 corners from rough_mask
    corners = [
        rough_mask[0:ch, 0:cw],  # Top-Left corner
        rough_mask[0:ch, w_orig - cw : w_orig],  # Top-Right corner
        rough_mask[h_orig - ch : h_orig, 0:cw],  # Bottom-Left corner
        rough_mask[h_orig - ch : h_orig, w_orig - cw : w_orig],  # Bottom-Right corner
    ]

    black_corners_count = 0
    for corner in corners:
        # Value 0 in rough_mask is equivalent to black pixel
        black_pixels = np.sum(corner == 0)
        total_pixels = ch * cw

        # If this corner contains more than corner_black_thresh (e.g., 60%) black
        if (black_pixels / total_pixels) > corner_black_thresh:
            black_corners_count += 1

    # If at least 3 corners are black, we assert this is scope border
    has_scope = black_corners_count >= 3

    # ==========================================
    # CASE 1: NO BLACK BORDER (NO SCOPE)
    # ==========================================
    if not has_scope:
        # Calculate mean color of entire image
        mean_val = img_np.mean(axis=(0, 1)).astype(np.uint8)

        # Find largest edge to create square canvas
        max_dim = max(h_orig, w_orig)
        square_canvas = np.full((max_dim, max_dim, 3), mean_val, dtype=np.uint8)

        # Center original image on square canvas
        y_offset = (max_dim - h_orig) // 2
        x_offset = (max_dim - w_orig) // 2
        square_canvas[y_offset : y_offset + h_orig, x_offset : x_offset + w_orig] = img_np

        # Smooth resize
        if max_dim > target_size:
            final_img = cv2.resize(
                square_canvas, (target_size, target_size), interpolation=cv2.INTER_AREA
            )
        else:
            final_img = cv2.resize(
                square_canvas, (target_size, target_size), interpolation=cv2.INTER_CUBIC
            )

        return final_img

    # ==========================================
    # CASE 2: HAS BLACK BORDER (HAS SCOPE)
    # ==========================================
    contours, _ = cv2.findContours(rough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_mask = np.zeros_like(rough_mask)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(solid_mask, [largest_contour], 0, 255, -1)
        x, y, w, h = cv2.boundingRect(largest_contour)

        img_cropped = img_np[y : y + h, x : x + w]
        mask_cropped = solid_mask[y : y + h, x : x + w]
    else:
        img_cropped = img_np.copy()
        mask_cropped = solid_mask.copy()

    kernel = np.ones((5, 5), np.uint8)
    eroded_mask = cv2.erode(mask_cropped, kernel, iterations=erosion_iters)

    skin_pixels = img_cropped[eroded_mask == 255]
    if len(skin_pixels) > 0:
        mean_val = skin_pixels.mean(axis=0)
    else:
        mean_val = np.array([0, 0, 0])

    mean_canvas = np.full(img_cropped.shape, mean_val, dtype=np.uint8)
    blur_kernel = blur_kernel if blur_kernel % 2 != 0 else blur_kernel + 1

    alpha = cv2.GaussianBlur(eroded_mask, (blur_kernel, blur_kernel), 0)
    alpha_3d = np.expand_dims(alpha.astype(float) / 255.0, axis=-1)

    blended_cropped = (img_cropped.astype(float) * alpha_3d) + (
        mean_canvas.astype(float) * (1.0 - alpha_3d)
    )
    blended_cropped = blended_cropped.astype(np.uint8)

    h_c, w_c = blended_cropped.shape[:2]
    max_dim = max(h_c, w_c)

    square_canvas = np.full((max_dim, max_dim, 3), mean_val, dtype=np.uint8)
    y_offset = (max_dim - h_c) // 2
    x_offset = (max_dim - w_c) // 2
    square_canvas[y_offset : y_offset + h_c, x_offset : x_offset + w_c] = blended_cropped

    if max_dim > target_size:
        final_img = cv2.resize(
            square_canvas, (target_size, target_size), interpolation=cv2.INTER_AREA
        )
    else:
        final_img = cv2.resize(
            square_canvas, (target_size, target_size), interpolation=cv2.INTER_CUBIC
        )

    return final_img


def run_offline_preprocessing(input_dir, output_dir):
    """Scan all images, process and save to new folder"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Get list of .jpg and .png images
    image_files = list(input_path.glob("*.jpg")) + list(input_path.glob("*.png"))

    print(f"Starting to process {len(image_files)} images from {input_dir}...")

    for img_path in tqdm(image_files):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Call Pipeline function
        processed_rgb = process_and_smart_resize(img_rgb)

        # Convert back to BGR to save with OpenCV
        processed_bgr = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR)

        # Consistently save in .jpg format in new folder
        save_path = output_path / f"{img_path.stem}.jpg"
        cv2.imwrite(str(save_path), processed_bgr)


if __name__ == "__main__":
    # Example: Process Train set of Sample Dataset
    INPUT_TRAIN_DIR = r"E:\pre-thesis\data\2019\derm12345\images_cropped"
    OUTPUT_TRAIN_DIR = r"E:\pre-thesis\data\2019\derm12345\processed_images_cropped"

    run_offline_preprocessing(INPUT_TRAIN_DIR, OUTPUT_TRAIN_DIR)
    print("\nDone! Images are now square, border-clean, and ready to push to ConvNeXt.")
