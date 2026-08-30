import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

# Add project root directory path to import from config
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from config import Config


def main(csv_path):
    if not os.path.exists(csv_path):
        print(f"Error: File '{csv_path}' not found")
        return

    print(f"Reading file: {csv_path}")
    df = pd.read_csv(csv_path)

    # Find columns corresponding to Config.CLASS_NAMES configuration
    class_cols = [col for col in Config.CLASS_NAMES if col in df.columns]

    if not class_cols:
        # Fallback in case CSV file has no column names matching Config
        class_cols = [
            col for col in df.columns if col != "image" and df[col].dtype in ["float64", "int64"]
        ]
        if not class_cols:
            print("Standard class columns not found in the CSV file.")
            return

    # Calculate total samples for each label and sort descending
    counts = df[class_cols].sum().sort_values(ascending=False)

    print("\n" + "=" * 45)
    print(f"CLASS DISTRIBUTION STATISTICS (Total: {len(df)} samples)")
    print("=" * 45)

    for cls_name, count in counts.items():
        percent = (count / len(df)) * 100
        print(f"{cls_name:<8}: {int(count):>6} samples ({percent:>5.2f}%)")

    # Draw Bar Chart
    plt.figure(figsize=(10, 6))
    bars = plt.bar(counts.index, counts.values, color="cornflowerblue", edgecolor="black", zorder=3)

    # Display number on top of each column
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + (counts.max() * 0.01),
            int(yval),
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.title(f"Class Distribution\n{os.path.basename(csv_path)}", fontsize=14, fontweight="bold")
    plt.xlabel("Classes", fontsize=12, fontweight="bold")
    plt.ylabel("Number of Images", fontsize=12, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)

    # Save chart as PNG image file
    output_filename = f"eda_{os.path.splitext(os.path.basename(csv_path))[0]}.png"
    # Save in the directory calling the script or same level as script
    out_path = os.path.join(os.getcwd(), output_filename)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved distribution chart to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count the number of samples in each class of the CSV file.")

    # Configure default path to the CSV file you are opening
    # default_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/csv/derm12345_labels.csv'))
    default_path = os.path.abspath(
        "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK/train/train.csv"
    )

    parser.add_argument(
        "--csv", type=str, default=default_path, help="Path to the CSV file to be analyzed"
    )

    args = parser.parse_args()
    main(args.csv)
