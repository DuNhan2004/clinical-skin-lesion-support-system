import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


def analyze_average_histogram():
    # Use sample_dataset for fast execution
    img_dir = Path(r"E:\pre-thesis\data\2019\sample_dataset\train")
    csv_path = img_dir / "train.csv"

    if not csv_path.exists():
        print(f"File {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    img_col = "image" if "image" in df.columns else df.columns[0]

    # Initialize array containing sum of histogram values (256 brightness levels)
    hist_sum = np.zeros((256, 1))
    valid_images = 0

    print("Calculating average Histogram...")
    for img_name in tqdm(df[img_col]):
        img_path = img_dir / f"{img_name}.jpg"
        if not img_path.exists():
            continue

        # Read image as Grayscale
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue

        # Calculate histogram for current image
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_sum += hist
        valid_images += 1

    if valid_images == 0:
        print("No images read.")
        return

    # Calculate average and draw chart
    hist_avg = hist_sum / valid_images

    plt.figure(figsize=(12, 6))  # Expand width slightly
    plt.plot(hist_avg, color="black", linewidth=2)
    plt.title(
        "Average Grayscale Histogram",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Grayscale Value (0 -> 255)", fontsize=12)
    plt.ylabel("Average number of pixels", fontsize=12)

    plt.axvspan(0, 5, color="red", alpha=0.2, label="Black border peak (Noise)")
    plt.axvspan(10, 30, color="green", alpha=0.2, label="Valley region (Ideal threshold)")

    plt.ylim(0, np.percentile(hist_avg[10:], 99) * 1.5)
    plt.xlim(0, 255)

    # --- X-AXIS UPDATE POINT ---
    # Divide ticks every 10 units and rotate 45 degrees for readability
    plt.xticks(np.arange(0, 256, 10), rotation=45)

    plt.grid(axis="both", linestyle="--", alpha=0.5)  # Enable vertical grid for easier alignment
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    analyze_average_histogram()
