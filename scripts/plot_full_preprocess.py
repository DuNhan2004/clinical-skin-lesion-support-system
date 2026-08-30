import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Add parent directory to path so we can import from pipeline.py
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import Config
from pipeline import process_and_smart_resize


def plot_full_preprocessing():
    image_path = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK_cropped/train/ISIC_0000277.jpg"

    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    # 1. Read Original Image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 2. Smart Resize & Alpha Blending (The offline processing step)
    smart_resized_img = process_and_smart_resize(image_rgb, target_size=Config.IMG_SIZE)

    # 3. Pytorch Transforms (The online loader step)
    transform = A.Compose(
        [
            A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),
            A.Normalize(mean=Config.MEAN, std=Config.STD),
            ToTensorV2(),
        ]
    )

    transformed = transform(image=smart_resized_img)
    tensor_img = transformed["image"]

    # Denormalize for viewing
    mean = np.array(Config.MEAN)
    std = np.array(Config.STD)
    processed_img = tensor_img.numpy().transpose(1, 2, 0)
    denormalized_img = processed_img * std + mean
    denormalized_img = np.clip(denormalized_img, 0, 1)

    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original
    axes[0].imshow(image_rgb)
    axes[0].set_title(f"1. Original Cropped Image\nShape: {image_rgb.shape}", fontsize=12, pad=10)
    axes[0].axis("off")

    # Smart Resized (Alpha Blending)
    axes[1].imshow(smart_resized_img)
    axes[1].set_title(
        f"2. Smart Resize (Alpha Blending)\nShape: {smart_resized_img.shape}", fontsize=12, pad=10
    )
    axes[1].axis("off")

    # Fully Preprocessed (Normalized)
    axes[2].imshow(denormalized_img)
    axes[2].set_title(
        f"3. Final Tensor (Norm -> Denorm)\nShape: {tensor_img.shape}", fontsize=12, pad=10
    )
    axes[2].axis("off")

    plt.suptitle(
        f"End-to-End Preprocessing Pipeline Visualization\n{os.path.basename(image_path)}",
        fontsize=15,
        y=0.98,
    )
    plt.tight_layout()

    output_path = "/home/dunhan/PycharmProjects/Thesis/full_preprocess_visualization.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    plot_full_preprocessing()
