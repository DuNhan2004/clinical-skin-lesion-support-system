import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Data
# ==========================================
data = {
    "Model": [
        "YOLO12n",
        "YOLO11n",
        "YOLOv8n",
        "YOLO26n",
        "YOLOv8 Large",
        "YOLOv11",
        "YOLOv8n Mixed"
    ],

    "mAP50": [0.9852, 0.9831, 0.9794, 0.9755, 0.9830, 0.9830, 0.9458],

    "mAP50_95": [0.7061, 0.6843, 0.6661, 0.6799,
                 np.nan, np.nan, np.nan],

    "Precision": [0.9633, 0.9680, 0.9480, 0.9645,
                  0.9620, 0.9580, 0.9341],

    "Recall": [0.9520, 0.9379, 0.9220, 0.9450,
               0.9440, 0.9540, 0.9024],

    "Inference_Time_ms": [1.87, 1.78, 1.45, 1.68,
                          9.88, 11.77, np.nan],

    "Params_M": [2.6, 2.6, 3.2, 2.4,
                 43.6, 25.3, 3.2],

    "FLOPs_G": [6.5, 6.5, 8.7, 5.4,
                165.4, 87.3, 8.7]
}

df = pd.DataFrame(data)

# ==========================================
# Better Visualization Function
# ==========================================
def plot_zoomed_bar(metric, title, ylabel, margin_ratio=0.15):

    values = df[metric].dropna()

    min_val = values.min()
    max_val = values.max()

    # Dynamic zoom range
    diff = max_val - min_val
    margin = diff * margin_ratio

    y_min = min_val - margin
    y_max = max_val + margin

    # Prevent negative axis for positive metrics
    y_min = max(0, y_min)

    # ======================================
    # Plot
    # ======================================
    plt.figure(figsize=(12, 6))

    bars = plt.bar(df["Model"], df[metric])

    plt.title(title, fontsize=15)
    plt.ylabel(ylabel)

    # Zoomed range
    plt.ylim(y_min, y_max)

    # Value labels
    for bar in bars:

        height = bar.get_height()

        if not np.isnan(height):

            plt.text(
                bar.get_x() + bar.get_width()/2,
                height,
                f"{height:.4f}",
                ha='center',
                va='bottom',
                fontsize=9
            )

    plt.xticks(rotation=15)

    plt.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

# ==========================================
# Main Plots
# ==========================================

plot_zoomed_bar(
    "mAP50",
    "mAP50 Comparison (Zoomed)",
    "mAP50"
)

plot_zoomed_bar(
    "Precision",
    "Precision Comparison (Zoomed)",
    "Precision"
)

plot_zoomed_bar(
    "Recall",
    "Recall Comparison (Zoomed)",
    "Recall"
)

plot_zoomed_bar(
    "mAP50_95",
    "mAP50-95 Comparison (Zoomed)",
    "mAP50-95"
)

# ==========================================
# Separate plots for latency/complexity
# because ranges are very different
# ==========================================

plot_zoomed_bar(
    "Inference_Time_ms",
    "Inference Time Comparison",
    "Inference Time (ms)"
)

plot_zoomed_bar(
    "Params_M",
    "Model Parameters Comparison",
    "Parameters (Millions)"
)

plot_zoomed_bar(
    "FLOPs_G",
    "FLOPs Comparison",
    "GFLOPs"
)