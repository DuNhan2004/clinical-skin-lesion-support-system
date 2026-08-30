import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from models import Baseline2_MetricLearning
from pipeline import get_standard_dataloaders, get_test_dataloader
from utils import print_evaluation_table


# ==========================================
# 1. FUNCTION TO FIND THRESHOLD FOR UNK (BASED ON EUCLIDEAN)
# ==========================================
def compute_unk_threshold_euclidean(val_loader, model, centroids, device):
    """Scan Validation set to get 95th Percentile of the nearest Distance"""
    print("\nExtracting Euclidean Distances from Validation set...")
    model.eval()
    val_min_distances = []

    with torch.no_grad():
        for images, _, _ in val_loader:
            images = images.to(device)
            features, _ = model(images)

            # Calculate distance from batch to 8 centroids
            distances = torch.cdist(features, centroids, p=2.0)

            # Get the minimum distance (distance to predicted class)
            min_dist, _ = torch.min(distances, dim=1)
            val_min_distances.extend(min_dist.cpu().numpy())

    # Threshold is the 95th Percentile (Only 5% of Val data is farther than this level)
    # threshold = np.percentile(val_min_distances, 95)
    # print(f"UNK Threshold (95th Percentile Distance): {threshold:.4f}")
    # return threshold
    return 0.0


# ==========================================
# 3. INFERENCE FUNCTION FOR TEST SET (EUCLIDEAN -> PROBABILITY)
# ==========================================
def inference_test_with_unk_euclidean(test_loader, model, centroids, threshold, device):
    print("\nStarting Inference on Test set...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in test_loader:
            images = images.to(device)
            features, _ = model(images)

            # Calculate Euclidean distance
            distances = torch.cdist(features, centroids, p=2.0)
            min_dist, preds = torch.min(distances, dim=1)

            # Convert Distance to Pseudo-Probability using negative Softmax
            # (Smaller distance -> Higher probability)
            pseudo_probs = F.softmax(-distances, dim=1)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = pseudo_probs[i].cpu().numpy().tolist()
                # --- LOGIC FOR DETECTING UNK USING DISTANCE ---
                # if dist_val > threshold:
                #     final_pred = 8  # Assign UNK label
                #     # If distance is greater than threshold, probability of being UNK is higher
                #     # Use difference ratio to simulate probability
                #     unk_prob = min(1.0, 1.0 - (threshold / dist_val))
                # else:
                #     final_pred = preds[i].item()
                #     unk_prob = 0.0

                final_pred = preds[i].item()
                all_preds.append(final_pred)
                # prob_vector.append(unk_prob)

                # Re-normalize total probability of 9 classes = 1.0 (Already have 9 classes due to num_classes=9)
                prob_vector = np.array(prob_vector)
                # prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


# ==========================================
# 4. MAIN RUNNER (EXP 2)
# ==========================================
def run_evaluation_exp2():
    print(f"Using device: {Config.DEVICE}")

    # Load Data
    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    # 1. Initialize Model & Centroids
    margin_tune = Config.EXP2_MARGIN
    model = Baseline2_MetricLearning(num_classes=9, feat_dim=1024).to(Config.DEVICE)
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f"EXP2_Metric_Margin_{margin_tune}_best.pth")
    centroid_path = os.path.join(Config.CHECKPOINT_DIR, f"centroids_margin_{margin_tune}.pt")

    if os.path.exists(weight_path) and os.path.exists(centroid_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        centroids = torch.load(centroid_path, map_location=Config.DEVICE, weights_only=True)
        print("Loaded pre-trained weights and Centroids.")
    else:
        print(
            "Weights or centroids file not found. Make sure you have run train_exp2.py first!"
        )
        return

    # 2. Run Evaluation Pipeline
    # unk_threshold = compute_unk_threshold_euclidean(val_loader, model, centroids, Config.DEVICE)
    unk_threshold = 0.0
    y_true, y_pred, y_probs = inference_test_with_unk_euclidean(
        test_loader, model, centroids, unk_threshold, Config.DEVICE
    )
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP2")


if __name__ == "__main__":
    run_evaluation_exp2()
