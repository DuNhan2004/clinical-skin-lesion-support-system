import cv2
import numpy as np
import torch
import os
import glob
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURATION ---
# 1. Model Paths
YOLO_PATH = 'runs/detect/runs/isic_final/lesion_model_cpu/weights/best.pt'
SAM_CHECKPOINT = 'medsam_box_best_vith.pth'
SAM_TYPE = 'vit_h'

# 2. Data Paths (From the Setup Script)
TEST_IMG_DIR = 'yolo_dataset_fixed/test/images'
TEST_MASK_DIR = 'yolo_dataset_fixed/test/masks'  # Ground Truths
OUTPUT_DIR = 'runs/medsam_evaluation_results'

# 3. Device
DEVICE = 'cpu'

print(f"Evaluation running on: {DEVICE}")


def calculate_iou(pred_mask, gt_mask):
    """Calculates Intersection over Union (IoU)"""
    intersection = np.logical_and(pred_mask, gt_mask)
    union = np.logical_or(pred_mask, gt_mask)
    if np.sum(union) == 0:
        return 0.0
    return np.sum(intersection) / np.sum(union)


def calculate_dice(pred_mask, gt_mask):
    """Calculates Dice Score (F1 Score)"""
    intersection = np.logical_and(pred_mask, gt_mask)
    return (2. * np.sum(intersection)) / (np.sum(pred_mask) + np.sum(gt_mask) + 1e-6)


def main():
    # Setup
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load Models
    print("Loading Models...")
    yolo = YOLO(YOLO_PATH)


    print(f"Loading SAM weights from {SAM_CHECKPOINT} to CPU...")
    sam = sam_model_registry[SAM_TYPE](checkpoint=None)
    with open(SAM_CHECKPOINT, "rb") as f:
        state_dict = torch.load(f, map_location=torch.device('cpu'))

    sam.load_state_dict(state_dict)

    sam.to(device=DEVICE)
    predictor = SamPredictor(sam)

    # Get Test Files
    img_files = sorted(list(Path(TEST_IMG_DIR).glob("*.jpg")) + list(Path(TEST_IMG_DIR).glob("*.png")))

    # Metrics Tracking
    ious = []
    dices = []

    print(f"Found {len(img_files)} test images. Starting evaluation...")

    for img_path in tqdm(img_files):
        filename = img_path.name
        # Find corresponding Ground Truth mask
        # ISIC dataset usually appends '_segmentation' or similar.
        # Adjust this logic to match your file naming!
        # E.g., Image: ISIC_0000.jpg -> Mask: ISIC_0000_segmentation.png

        base_name = img_path.stem  # ISIC_0000
        mask_name_guess = f"{base_name}_segmentation.png"
        gt_path = os.path.join(TEST_MASK_DIR, mask_name_guess)

        # Check if GT exists
        if not os.path.exists(gt_path):
            # Try searching without suffix just in case
            gt_path = os.path.join(TEST_MASK_DIR, f"{base_name}.png")
            if not os.path.exists(gt_path):
                # print(f"Skipping {filename}: Ground Truth mask not found.")
                continue

        # 1. Read Image & Ground Truth
        image = cv2.imread(str(img_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        # Binarize GT (Ensure it's 0 or 1)
        _, gt_mask = cv2.threshold(gt_mask, 127, 1, cv2.THRESH_BINARY)

        # 2. Run YOLO
        results = yolo(image, conf=0.25, verbose=False)

        if len(results[0].boxes) == 0:
            # YOLO missed the lesion -> IoU = 0
            ious.append(0)
            dices.append(0)
            continue

        # 3. Run SAM (Using YOLO Box)
        predictor.set_image(image_rgb)

        # Get the highest confidence box
        box = results[0].boxes.xyxy.cpu().numpy()[0]  # [x1, y1, x2, y2]

        # Predict Mask
        masks, scores, logits = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box[None, :],
            multimask_output=False,
        )
        sam_mask = masks[0].astype(np.uint8)  # 0 or 1

        # 4. Calculate Metrics
        iou = calculate_iou(sam_mask, gt_mask)
        dice = calculate_dice(sam_mask, gt_mask)

        ious.append(iou)
        dices.append(dice)

        # 5. Save Visualization (Only for the first 20 to save space)
        if len(ious) <= 20:
            # Create a comparison image: [Original+Box | SAM Mask | GT Mask]
            vis_img = image.copy()
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red Box

            # Green Overlay for SAM
            sam_overlay = np.zeros_like(vis_img)
            sam_overlay[sam_mask == 1] = [0, 255, 0]
            vis_img = cv2.addWeighted(vis_img, 0.7, sam_overlay, 0.3, 0)

            # Blue Overlay for Ground Truth (Edges only for clarity)
            gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_img, gt_contours, -1, (255, 0, 0), 2)  # Blue Border

            # Add Text
            cv2.putText(vis_img, f"IoU: {iou:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.imwrite(os.path.join(OUTPUT_DIR, f"eval_{filename}"), vis_img)

    # Final Report
    mean_iou = np.mean(ious)
    mean_dice = np.mean(dices)

    print("-" * 40)
    print("EVALUATION REPORT")
    print(f"Processed Images: {len(ious)}")
    print(f"Mean IoU: {mean_iou:.4f} ({(mean_iou * 100):.2f}%)")
    print(f"Mean Dice Score: {mean_dice:.4f}")
    print(f"Visual results saved to: {OUTPUT_DIR}")
    print("-" * 40)


if __name__ == "__main__":
    main()