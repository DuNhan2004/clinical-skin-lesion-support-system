import os

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
from albumentations.pytorch import ToTensorV2


def plot_preprocessing():
    image_path = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK_cropped/train/ISIC_0000277.jpg"

    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    # Read the image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Define the transform as used in app/inference.py
    transform = A.Compose(
        [
            A.Resize(384, 384),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    # Apply transform
    transformed = transform(image=image_rgb)
    tensor_img = transformed["image"]

    # Denormalize for visualization
    # We want to show what the model actually "sees", but mapped back to 0-1 for matplotlib
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Convert tensor (C, H, W) to numpy array (H, W, C)
    processed_img = tensor_img.numpy().transpose(1, 2, 0)

    # Denormalize
    denormalized_img = processed_img * std + mean
    denormalized_img = np.clip(denormalized_img, 0, 1)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Original Image
    axes[0].imshow(image_rgb)
    axes[0].set_title(f"Original Cropped Image\nOriginal Shape: {image_rgb.shape}", fontsize=12)
    axes[0].axis("off")

    # Preprocessed Image
    axes[1].imshow(denormalized_img)
    axes[1].set_title(
        f"After Preprocessing (Resize + Normalize)\nTensor Shape: {tensor_img.shape}", fontsize=12
    )
    axes[1].axis("off")

    plt.suptitle(
        f"Preprocessing Pipeline Visualization\n{os.path.basename(image_path)}", fontsize=14, y=0.98
    )
    plt.tight_layout()

    output_path = "preprocess_visualization.png"
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    plot_preprocessing()
