import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def count_classes(csv_path):
    print(f"Loading CSV: {csv_path}...")

    # 1. Read the CSV file
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[!] Error: File not found at {csv_path}")
        return

    # 2. Get label columns, skip the 'image' column
    classes = df.columns[1:]

    # 3. Count images by summing the columns
    # df[classes].sum() adds all 1.0 values together
    # .sort_values(ascending=False) sorts from highest to lowest
    class_counts = df[classes].sum().sort_values(ascending=False)

    # 4. Print textual results
    print("\n" + "=" * 45)
    print(" IMAGE COUNT PER CLASS")
    print("=" * 45)

    for cls, count in class_counts.items():
        # Formatted printing
        print(f"Class {cls:<5}: {int(count):>7} images")

    print("-" * 45)
    print(f"Total unique records: {len(df)}")
    print("=" * 45)

    # 5. Plot a visual bar chart
    plt.figure(figsize=(12, 6))

    # Draw using seaborn
    # If palette error occurs, add hue=class_counts.index parameter
    ax = sns.barplot(
        x=class_counts.index,
        y=class_counts.values,
        hue=class_counts.index,
        palette="viridis",
        legend=False,
    )

    # Add numbers on top of bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:  # Only print number if bar is greater than 0
            ax.annotate(
                f"{int(height)}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=10,
                color="black",
                xytext=(0, 5),
                textcoords="offset points",
            )

    # Decorate the chart
    plt.title("Class Distribution in Training Set", fontsize=16, fontweight="bold")
    plt.xlabel("Disease Classes", fontsize=12)
    plt.ylabel("Number of Images", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # Save and show
    plt.savefig("class_distribution.png", dpi=300, bbox_inches="tight")
    print("\n[graph] Saved plot to file: 'class_distribution.png'.")
    plt.show()


# --- EXECUTION ---
if __name__ == "__main__":
    # Update this path
    CSV_FILE = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK_cropped/train/train.csv"

    count_classes(CSV_FILE)
