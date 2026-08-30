import matplotlib.pyplot as plt


def plot_comparison():
    # Data from the logs
    devices = ["GPU (CUDA)", "CPU"]
    times = [0.70, 2.57]

    # Create the plot
    plt.figure(figsize=(8, 6))
    bars = plt.bar(devices, times, color=["#4CAF50", "#2196F3"], width=0.5)

    # Add titles and labels
    plt.title(
        "Inference Time Comparison: GPU vs CPU\n(YOLO + ViT-ViM for 9 Lesions)", fontsize=14, pad=15
    )
    plt.ylabel("Inference Time (Seconds)", fontsize=12)
    plt.xlabel("Compute Device", fontsize=12)

    # Add the exact time values on top of the bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.05,
            f"{yval}s",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    # Add grid and adjust layout
    plt.ylim(0, max(times) * 1.2)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()

    # Save the plot
    output_path = "inference_time_comparison.png"
    plt.savefig(output_path, dpi=300)
    print(f"Plot successfully saved to {output_path}")


if __name__ == "__main__":
    plot_comparison()
