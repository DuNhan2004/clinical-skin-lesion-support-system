import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Set academic plotting style
plt.rcParams.update(
    {
        "font.size": 12,
        "font.family": "sans-serif",
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    }
)


def pipeline_demo(image_path, threshold=15, blur_kernel=51, erosion_iters=3):
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return

    # Load image
    img_bgr = cv2.imread(image_path)
    img_np = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    stages = []
    titles = []

    stages.append(img_np)
    titles.append("1. Original Image\n(With Artifacts/Vignetting)")

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 1. Initial rough threshold
    _, rough_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    stages.append(rough_mask)
    titles.append(f"2. Rough Binary Mask\n(Threshold={threshold})")

    # 2. OUTSIDE-IN DETECTION
    contours, _ = cv2.findContours(rough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_mask = np.zeros_like(rough_mask)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)

        # 3. SOLID FILL
        cv2.drawContours(solid_mask, [largest_contour], 0, 255, -1)

        # Visualizing the bounding box on the solid mask for demo purposes
        box_vis = cv2.cvtColor(solid_mask, cv2.COLOR_GRAY2RGB)
        x, y, w, h = cv2.boundingRect(largest_contour)
        cv2.rectangle(box_vis, (x, y), (x + w, y + h), (255, 0, 0), 10)  # Red box

        stages.append(box_vis)
        titles.append("3. Solid Mask & Bounding Box\n(Morphology Preserved)")

        img_cropped = img_np[y : y + h, x : x + w]
        mask_cropped = solid_mask[y : y + h, x : x + w]
    else:
        img_cropped = img_np.copy()
        mask_cropped = solid_mask.copy()
        stages.append(solid_mask)
        titles.append("3. Solid Mask (Failed)")

    # 4. Proceed with Erosion
    kernel = np.ones((5, 5), np.uint8)
    eroded_mask = cv2.erode(mask_cropped, kernel, iterations=erosion_iters)

    stages.append(eroded_mask)
    titles.append(f"4. Eroded Cropped Mask\n(Iters={erosion_iters})")

    # Calculate mean color from the skin area
    skin_pixels = img_cropped[eroded_mask == 255]
    if len(skin_pixels) > 0:
        mean_val = skin_pixels.mean(axis=0)
    else:
        mean_val = np.array([0, 0, 0])

    mean_canvas = np.full(img_cropped.shape, mean_val, dtype=np.uint8)

    # Ensure blur kernel is odd
    blur_kernel = blur_kernel if blur_kernel % 2 != 0 else blur_kernel + 1

    # 5. Alpha Blending
    alpha = cv2.GaussianBlur(eroded_mask, (blur_kernel, blur_kernel), 0)
    alpha_3d = alpha.astype(float) / 255.0
    alpha_3d = np.expand_dims(alpha_3d, axis=-1)

    blended = (img_cropped.astype(float) * alpha_3d) + (
        mean_canvas.astype(float) * (1.0 - alpha_3d)
    )
    blended = blended.astype(np.uint8)

    stages.append(blended)
    titles.append("5. Final Alpha-Blended Crop\n(Seamless Padding)")

    # Plotting
    fig, axes = plt.subplots(1, 5, figsize=(20, 5), dpi=300)

    for i, ax in enumerate(axes):
        if len(stages[i].shape) == 2:
            ax.imshow(stages[i], cmap="gray")
        else:
            ax.imshow(stages[i])
        ax.set_title(titles[i], fontweight="bold", pad=10)
        ax.axis("off")

    plt.tight_layout()
    save_path = "fig_artifact_pipeline.png"
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved pipeline demonstration to: {save_path}")
    plt.close()


if __name__ == "__main__":
    TEST_IMAGE_PATH = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK/train/ISIC_0000006.jpg"
    pipeline_demo(TEST_IMAGE_PATH)
