import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import Config
from models import Baseline1_Standard
from pipeline import get_standard_dataloaders, get_test_dataloader
from utils import print_evaluation_table


# ==========================================
# 1. FUNCTION TO FIND THRESHOLD FOR UNK (FROM VAL SET)
# ==========================================
def compute_unk_threshold_softmax(val_loader, model, device):
    print("\nExtracting Softmax Scores from Validation set (Only 8 ID Classes)...")
    model.eval()
    val_scores = []

    with torch.no_grad():
        for images, _, _ in tqdm(val_loader, desc="Scanning Validation"):
            images = images.to(device)
            logits = model(images)

            # Only take the first 8 nodes (ID classes) because the 9th node is not trained
            probs = F.softmax(logits[:, :8], dim=1)

            # Get maximum probability (Maximum Softmax Probability)
            max_probs, _ = torch.max(probs, dim=1)
            val_scores.extend(max_probs.cpu().numpy())

    # The threshold is the 5th Percentile (Meaning only 5% of ID data is rejected/misclassified as OOD)
    threshold = np.percentile(val_scores, 5)
    print(f"UNK Threshold (5th Percentile MSP): {threshold:.4f}")
    return threshold


# ==========================================
# 3. INFERENCE FUNCTION FOR TEST SET
# ==========================================
def inference_test_with_unk(test_loader, model, threshold, device):
    print("\nStarting Inference on Test set (Including UNK)...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            logits = model(images)

            # Only calculate Softmax on 8 ID classes
            id_probs = F.softmax(logits[:, :8], dim=1)
            max_probs, preds = torch.max(id_probs, dim=1)

            # Pre-create column 0 for the 9th class (UNK)
            zero_col = torch.zeros((id_probs.shape[0], 1), device=device)
            full_probs = torch.cat([id_probs, zero_col], dim=1)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = full_probs[i].cpu().numpy()
                max_p = max_probs[i].item()

                # --- OOD DETECTION LOGIC ---
                if max_p < threshold:
                    final_pred = 8  # Low confidence -> Predict as UNK
                    # Estimate UNK probability (inversely proportional to max_p)
                    unk_prob = 1.0 - max_p
                else:
                    final_pred = preds[i].item()  # High confidence -> Keep ID label
                    unk_prob = 0.0

                all_preds.append(final_pred)

                # Overwrite UNK probability at index 8 of the vector
                prob_vector[8] = unk_prob

                # Re-normalize so the sum of 9 classes equals 1.0
                prob_vector = prob_vector / np.sum(prob_vector)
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
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Successfully loaded pre-trained weights.")
    else:
        print("Weights file not found, running with Random Weights. Please train first!")
        return

    # 1. Find Threshold from Validation
    unk_threshold = compute_unk_threshold_softmax(val_loader, model, Config.DEVICE)

    # 2. Inference on Test set
    y_true, y_pred, y_probs = inference_test_with_unk(
        test_loader, model, unk_threshold, Config.DEVICE
    )

    # 3. Print results
    print_evaluation_table(
        y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP1 (MSP OOD DETECTION)"
    )


if __name__ == "__main__":
    run_evaluation()
