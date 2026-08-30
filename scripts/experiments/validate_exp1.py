import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from models import Baseline1_Standard
from pipeline import get_standard_dataloaders, get_test_dataloader
from utils import print_evaluation_table


# ==========================================
# 1. FUNCTION TO FIND THRESHOLD FOR UNK (FROM VAL SET)
# ==========================================
def compute_unk_threshold_softmax(val_loader, model, device):
    print("\nExtracting Softmax Scores from Validation set...")
    model.eval()
    val_scores = []

    with torch.no_grad():
        for images, _, _ in val_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            max_probs, _ = torch.max(probs, dim=1)
            val_scores.extend(max_probs.cpu().numpy())

    # threshold = np.percentile(val_scores, 5)
    # print(f"UNK Threshold (5th Percentile): {threshold:.4f}")
    # return threshold
    return 0.0


# ==========================================
# 3. INFERENCE FUNCTION FOR TEST SET
# ==========================================
def inference_test_with_unk(test_loader, model, threshold, device):
    print("\nStarting Inference on Test set...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)

            max_probs, preds = torch.max(probs, dim=1)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = probs[i].cpu().numpy().tolist()

                # if max_probs[i].item() < threshold:
                #     final_pred = 8  # UNK
                #     unk_prob = 1.0 - max_probs[i].item()
                # else:
                #     final_pred = preds[i].item()
                #     unk_prob = 0.0

                final_pred = preds[i].item()
                all_preds.append(final_pred)

                # prob_vector.append(unk_prob)

                prob_vector = np.array(prob_vector)
                # prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


# ==========================================
# 4. MAIN RUNNER
# ==========================================
def run_evaluation():
    print(f"Using device: {Config.DEVICE}")

    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    model = Baseline1_Standard(num_classes=9).to(Config.DEVICE)

    weight_path = os.path.join(Config.CHECKPOINT_DIR, "EXP1_Baseline_best.pth")

    if os.path.exists(weight_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Loaded pre-trained weights.")
    else:
        print("No weights file found, running with Random Weights.")

    # unk_threshold = compute_unk_threshold_softmax(val_loader, model, Config.DEVICE)
    unk_threshold = 0.0
    y_true, y_pred, y_probs = inference_test_with_unk(
        test_loader, model, unk_threshold, Config.DEVICE
    )
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP1")


if __name__ == "__main__":
    run_evaluation()
