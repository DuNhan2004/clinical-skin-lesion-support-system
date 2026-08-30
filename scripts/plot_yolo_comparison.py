import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_yolo_comparison():
    csv_path = "/home/dunhan/PycharmProjects/Thesis/YOLO/yolo_comparison.csv"

    # Check if the file exists, otherwise use hardcoded data from the prompt
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            # Basic validation
            if "Model" not in df.columns:
                raise ValueError("Model column missing")
        except Exception as e:
            print(f"Error reading CSV {e}, using provided fallback data.")
            df = None
    else:
        df = None

    if df is None:
        csv_data = """Model,mAP50,mAP50-95,Precision,Recall,Inference_Time_ms
YOLO12,0.9852,0.7061,0.9633,0.952,1.87
YOLO11,0.9831,0.6843,0.968,0.9379,1.78
YOLOv8,0.9794,0.6661,0.948,0.922,1.45
YOLO26,0.9755,0.6799,0.9645,0.945,1.68"""
        df = pd.read_csv(io.StringIO(csv_data))

    models = df["Model"].tolist()

    # Set up the figure with 2 subplots: Performance metrics and Inference Time
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 1]})

    # ==========================================
    # 1. Grouped Bar Chart for Performance Metrics
    # ==========================================
    metrics = ["mAP50", "mAP50-95", "Precision", "Recall"]
    x = np.arange(len(models))
    width = 0.2  # width of the bars
    multiplier = 0

    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    for i, metric in enumerate(metrics):
        offset = width * multiplier
        rects = ax1.bar(
            x + offset,
            df[metric],
            width,
            label=metric,
            color=colors[i],
            edgecolor="white",
            linewidth=1,
        )

        # Highlight highest value in this metric
        max_val = df[metric].max()
        for bar in rects:
            yval = bar.get_height()
            if yval == max_val:
                # Add text annotation above the highest bar
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    yval + 0.01,
                    f"{yval:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                    color="black",
                )
                # Add hatch pattern to highlight visually
                bar.set_hatch("///")
                bar.set_edgecolor("black")
                bar.set_linewidth(1.5)

        multiplier += 1

    ax1.set_ylabel("Scores", fontsize=12)
    ax1.set_title(
        "Detection Performance Metrics Comparison\n(Highest Value Highlighted)", fontsize=14, pad=15
    )
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(models, fontsize=11)

    # Place legend inside or slightly above
    ax1.legend(loc="upper right", ncol=2, framealpha=0.9)
    ax1.set_ylim(0.5, 1.1)  # Focus on the relevant range, slightly expanded for text
    ax1.grid(axis="y", linestyle="--", alpha=0.7)

    # ==========================================
    # 2. Bar Chart for Inference Time
    # ==========================================
    bars = ax2.bar(
        models, df["Inference_Time_ms"], color="#9467bd", width=0.6, edgecolor="white", linewidth=1
    )
    ax2.set_ylabel("Inference Time (ms)", fontsize=12)
    ax2.set_title("Inference Speed Comparison\n(Highest Value Highlighted)", fontsize=14, pad=15)
    ax2.set_ylim(0, max(df["Inference_Time_ms"]) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    ax2.set_xticklabels(models, fontsize=11)

    max_time = df["Inference_Time_ms"].max()
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()

        # Highlight highest time
        if yval == max_time:
            weight = "bold"
            color = "black"
            fontsize = 12
            bar.set_hatch("///")
            bar.set_edgecolor("black")
            bar.set_linewidth(1.5)
        else:
            weight = "normal"
            color = "black"
            fontsize = 11

        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.02,
            f"{yval}",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight=weight,
            color=color,
        )

    plt.tight_layout()
    output_path = "/home/dunhan/PycharmProjects/Thesis/yolo_comparison_plot.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    plot_yolo_comparison()
