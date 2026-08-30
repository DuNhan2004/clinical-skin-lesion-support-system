import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

# Set academic plotting style
plt.rcParams.update(
    {
        "font.size": 12,
        "font.family": "sans-serif",
        "axes.labelsize": 12,
        "axes.titlesize": 14,
    }
)


def pipeline_demo_comparison(image_path):
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return

    # Load image
    img_bgr = cv2.imread(image_path)
    img_np = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    stages = []
    titles = []

    # Use actual YOLO model to detect the lesion
    yolo_model = YOLO(
        "/home/dunhan/PycharmProjects/Thesis/runs/detect/runs/isic_final/lesion_model_12_gpu-3/weights/best.pt"
    )
    results = yolo_model(image_path, verbose=False)

    # Default to center of image if nothing is found (fallback)
    h_img, w_img, _ = img_np.shape
    x, y, w, h = int(w_img * 0.2), int(h_img * 0.2), int(w_img * 0.6), int(h_img * 0.6)

    if len(results) > 0 and len(results[0].boxes) > 0:
        # Take the first detected box
        box = results[0].boxes.xywh[0].cpu().numpy()
        x_center, y_center, w, h = box
        w, h = int(w), int(h)
        x = max(0, int(x_center - w / 2))
        y = max(0, int(y_center - h / 2))

        # Ensure box doesn't go out of bounds
        x = min(x, w_img - 1)
        y = min(y, h_img - 1)
        w = min(w, w_img - x)
        h = min(h, h_img - y)

    # 1. Original Image with YOLO Box
    img_with_box = img_np.copy()
    cv2.rectangle(img_with_box, (x, y), (x + w, y + h), (255, 0, 0), 10)
    stages.append(img_with_box)
    titles.append("1. Original Image\nwith YOLO Bounding Box")

    # 2. Raw YOLO Crop
    raw_crop = img_np[y : y + h, x : x + w]
    stages.append(raw_crop)
    titles.append(f"2. Raw YOLO Crop\n(Size: {w}x{h})")

    # 3. Naive Resize (Standard Deep Learning approach)
    naive_resize = cv2.resize(raw_crop, (384, 384))
    stages.append(naive_resize)
    titles.append("3. Naive Resize to 384x384\n(Aspect Ratio Distorted!)")

    # 4. Our Pipeline Output
    # Re-run pipeline logic to get the final image
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    _, rough_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(rough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    solid_mask = np.zeros_like(rough_mask)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(solid_mask, [largest_contour], 0, 255, -1)

    mask_cropped = solid_mask[y : y + h, x : x + w]

    eroded_mask = cv2.erode(mask_cropped, np.ones((5, 5), np.uint8), iterations=3)
    skin_pixels = raw_crop[eroded_mask == 255]
    mean_val = skin_pixels.mean(axis=0) if len(skin_pixels) > 0 else np.array([0, 0, 0])
    mean_canvas = np.full(raw_crop.shape, mean_val, dtype=np.uint8)

    alpha = cv2.GaussianBlur(eroded_mask, (51, 51), 0)
    alpha_3d = np.expand_dims(alpha.astype(float) / 255.0, axis=-1)
    blended = (raw_crop.astype(float) * alpha_3d) + (mean_canvas.astype(float) * (1.0 - alpha_3d))
    blended = blended.astype(np.uint8)

    # Square pad the blended image without distortion
    max_dim = max(w, h)
    squared_blended = np.full((max_dim, max_dim, 3), mean_val, dtype=np.uint8)
    start_y = (max_dim - h) // 2
    start_x = (max_dim - w) // 2
    squared_blended[start_y : start_y + h, start_x : start_x + w] = blended

    # Finally resize the squared image
    smart_resize = cv2.resize(squared_blended, (384, 384))

    stages.append(smart_resize)
    titles.append("4. Our Pipeline Output\n(Aspect Ratio Preserved)")

    # Plotting
    fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=300)

    for i, ax in enumerate(axes):
        ax.imshow(stages[i])
        ax.set_title(titles[i], fontweight="bold", pad=10)
        ax.axis("off")

    plt.tight_layout()
    save_path = "fig_yolo_naive_vs_smart.png"
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved comparison to: {save_path}")
    plt.close()


if __name__ == "__main__":
    TEST_IMAGE_PATH = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK/train/ISIC_0000006.jpg"
    pipeline_demo_comparison(TEST_IMAGE_PATH)
