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


def plot_tradeoff():
    # ---------------------------------------------------------
    # PLOT 1: The Generalization vs. Safety Trade-off
    # ---------------------------------------------------------
    categories_1 = [
        "Balanced Multiclass\nAccuracy (Generalization)",
        "UNK Recall\n(Clinical Safety / OOD)",
    ]
    gessert_scores = [0.636, 0.003]
    proposed_scores = [0.555, 0.315]

    x = np.arange(len(categories_1))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    # Using academic colors (Gray for baseline, Steel Blue for proposed)
    rects1 = ax.bar(
        x - width / 2,
        gessert_scores,
        width,
        label="Prior Art (Gessert et al.)",
        color="#d3d3d3",
        edgecolor="black",
    )
    rects2 = ax.bar(
        x + width / 2,
        proposed_scores,
        width,
        label="Proposed (CrossAtt + ViM)",
        color="#4682b4",
        edgecolor="black",
    )

    ax.set_ylabel("Metric Score")
    ax.set_title(
        "Architectural Trade-off: Generalization vs. Clinical Safety", pad=15, fontweight="bold"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(categories_1)
    ax.set_ylim(0, 0.8)
    ax.legend()

    # Add value labels on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

    autolabel(rects1)
    autolabel(rects2)

    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("fig_ood_safety.png")
    print("Saved: fig_ood_safety.png")
    plt.close()


def plot_major_classes():
    # ---------------------------------------------------------
    # PLOT 2: Primary Cancer Detection (Major Classes)
    # ---------------------------------------------------------
    categories_2 = ["Melanoma\n(MEL)", "Basal Cell Carcinoma\n(BCC)", "Melanocytic Nevus\n(NV)"]
    gessert_recall = [0.594, 0.721, 0.710]
    proposed_recall = [0.711, 0.758, 0.844]

    x2 = np.arange(len(categories_2))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    # Using academic colors (Gray for baseline, Indian Red for proposed to highlight danger/cancers)
    rects3 = ax.bar(
        x2 - width / 2,
        gessert_recall,
        width,
        label="Prior Art (Gessert et al.)",
        color="#d3d3d3",
        edgecolor="black",
    )
    rects4 = ax.bar(
        x2 + width / 2,
        proposed_recall,
        width,
        label="Proposed (CrossAtt + ViM)",
        color="#cd5c5c",
        edgecolor="black",
    )

    ax.set_ylabel("Recall (Sensitivity)")
    ax.set_title("Recall Comparison on Primary Diagnostic Categories", pad=15, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(categories_2)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left")

    # Add value labels
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

    autolabel(rects3)
    autolabel(rects4)

    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("fig_major_classes.png")
    print("Saved: fig_major_classes.png")
    plt.close()


if __name__ == "__main__":
    plot_tradeoff()
    plot_major_classes()
