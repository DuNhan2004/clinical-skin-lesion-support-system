import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import torch
from tqdm import tqdm

from config import Config
from models import Baseline2_MetricLearning
from pipeline import get_standard_dataloaders


def compute_mahalanobis_parameters(train_loader, margin_tune, device="cuda"):
    print("\nExtracting features from Train set to calculate Mahalanobis statistics...")

    # Initialize model
    model = Baseline2_MetricLearning(num_classes=9, feat_dim=1024).to(device)
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f"EXP2_Metric_Margin_{margin_tune}_best.pth")

    if not os.path.exists(weight_path):
        print(f"Pre-trained weights not found at {weight_path}!")
        return None

    # Load best weights (Do not retrain)
    checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_features = []
    all_labels = []

    # Scan Train Loader (Contains only 8 ID Classes)
    with torch.no_grad():
        for images, labels_str, _ in tqdm(train_loader, desc="Extracting Train Features"):
            images = images.to(device)
            labels = [Config.CLASS_MAP[label] for label in labels_str]

            features, _ = model(images)
            all_features.append(features.cpu())
            all_labels.extend(labels)

    all_features = torch.cat(all_features, dim=0)  # Shape: [N, 1024]
    all_labels = torch.tensor(all_labels)

    # ========================================================
    # 1. CALCULATE CLASS-CONDITIONAL MEANS (8 ID Classes)
    # ========================================================
    num_id_classes = 8
    means = torch.zeros((num_id_classes, all_features.shape[1]), dtype=torch.float32)

    for c in range(num_id_classes):
        class_feats = all_features[all_labels == c]
        if len(class_feats) > 0:
            means[c] = class_feats.mean(dim=0)

    # ========================================================
    # 2. CALCULATE TIED COVARIANCE & PRECISION MATRIX (Shared)
    # ========================================================
    print("Calculating Tied Covariance and Precision Matrix...")

    # Calculate centered features (X - Mu_c)
    centered_features = all_features.clone()
    for c in range(num_id_classes):
        mask = all_labels == c
        centered_features[mask] -= means[c]

    N = centered_features.shape[0]

    # Tied Covariance Matrix
    cov_matrix = (centered_features.T @ centered_features) / N

    # Add Epsilon (Jitter) to ensure numerical Stability during inversion
    epsilon = 1e-6
    cov_matrix += epsilon * torch.eye(cov_matrix.shape[0])

    # Precision Matrix = Inverse of Covariance Matrix
    precision_matrix = torch.linalg.inv(cov_matrix)

    # ========================================================
    # 3. SAVE STATISTICS (MEANS & PRECISION)
    # ========================================================
    stats_path = os.path.join(Config.CHECKPOINT_DIR, f"mahalanobis_stats_margin_{margin_tune}.pt")
    torch.save({"means": means, "precision": precision_matrix}, stats_path)

    print(f"Successfully saved Mahalanobis Means and Precision Matrix at {stats_path}")
    return stats_path


if __name__ == "__main__":
    # Only call train_loader because we calculate ID statistics
    train_loader, _ = get_standard_dataloaders()
    compute_mahalanobis_parameters(
        train_loader, margin_tune=Config.EXP2_MARGIN, device=Config.DEVICE
    )
