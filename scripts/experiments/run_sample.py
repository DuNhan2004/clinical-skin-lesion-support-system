import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    multilabel_confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader

# Import from your files (assuming you save classes in corresponding files)
from config import Config
from models import Baseline1_Standard
from pipeline import ISICDataset

# Define class map (Including UNK)
CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
CLASS_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def compute_unk_threshold_softmax(val_loader, model, device):
    """Return the fifth-percentile maximum-softmax score on validation data."""
    model.eval()
    validation_scores = []

    with torch.no_grad():
        for images, _, _ in val_loader:
            logits = model(images.to(device))
            probabilities = F.softmax(logits, dim=1)
            validation_scores.extend(probabilities.max(dim=1).values.cpu().numpy())

    if not validation_scores:
        raise ValueError("Cannot compute an OOD threshold from an empty validation set")

    threshold = float(np.percentile(validation_scores, 5))
    print(f"UNK threshold (5th-percentile MSP): {threshold:.4f}")
    return threshold


# ==========================================
# EVALUATION METRICS TABLE FUNCTION
# ==========================================
def print_evaluation_table(y_true, y_pred, y_probs):
    print("\n" + "=" * 80)
    print("EVALUATION METRICS REPORT")
    print("=" * 80)

    # Balanced Accuracy
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    print(f"Balanced Multiclass Accuracy: {bal_acc:.4f} (Mean Recall)\n")

    # Calculate TP, TN, FP, FN for each class
    mcm = multilabel_confusion_matrix(y_true, y_pred, labels=np.arange(9))

    metrics = []
    for idx, name in enumerate(CLASS_NAMES):
        tn, fp, fn, tp = mcm[idx].ravel()
        support = tp + fn

        # Handle division by zero
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        # Handle AUC and Avg Prec
        try:
            auc = roc_auc_score((y_true == idx).astype(int), y_probs[:, idx])
            ap = average_precision_score((y_true == idx).astype(int), y_probs[:, idx])
        except ValueError:
            auc, ap = np.nan, np.nan  # Error if batch is too small without enough classes

        metrics.append([name, float(support), auc, ap, acc, sens, spec, ppv, npv, dice])

    # Create DataFrame for pretty printing
    df = pd.DataFrame(
        metrics,
        columns=[
            "Class",
            "Support",
            "AUC",
            "Avg Prec",
            "Accuracy",
            "Sens (Recall)",
            "Spec",
            "PPV (Prec)",
            "NPV",
            "Dice (F1)",
        ],
    )
    df.set_index("Class", inplace=True)

    # Add Macro Average row
    macro_avg = df.mean()
    macro_avg["Support"] = df["Support"].sum()  # Support is the sum
    df.loc["Macro Avg"] = macro_avg

    # Print Format
    pd.options.display.float_format = "{:.3f}".format
    print(df.to_string())

    print("\n" + "=" * 80)
    print("CONFUSION MATRIX (TEST SET)")
    print("=" * 80)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(9))
    cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    print(cm_df.to_string())


# ==========================================
# INFERENCE FUNCTION FOR TEST SET (HANDLING UNK)
# ==========================================
def inference_test_with_unk(test_loader, model, threshold, device):
    print("\nStarting Inference on Test set...")
    model.eval()

    all_preds = []
    all_trues = []
    all_probs = []  # For calculating AUC for 9 classes

    with torch.no_grad():
        for images, labels_str, _ in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)  # probs has shape [Batch, 8]

            max_probs, preds = torch.max(probs, dim=1)

            for i in range(len(preds)):
                true_idx = CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = probs[i].cpu().numpy().tolist()

                # --- UNK DETECTION LOGIC ---
                if max_probs[i].item() < threshold:
                    # Assign label as UNK (Index 8)
                    final_pred = 8
                    # Calculate Outlier prob for UNK AUC
                    unk_prob = 1.0 - max_probs[i].item()
                else:
                    final_pred = preds[i].item()
                    unk_prob = 0.0

                all_preds.append(final_pred)

                # Append UNK class probability to vector for 9 dimensions
                prob_vector.append(unk_prob)

                # Normalize sum of 9 class probabilities to 1.0
                prob_vector = np.array(prob_vector)
                prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


# ==========================================
# MAIN RUNNER (TEST RUN ON SAMPLE)
# ==========================================
def run_experiment_sample():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Initialize Dataset & DataLoader
    # NOTE: Change path to your sample_dataset
    BASE_SAMPLE_DIR = r"E:\pre-thesis\data\2019\sample_dataset"

    df_val = pd.read_csv(os.path.join(BASE_SAMPLE_DIR, "val", "val.csv"))
    val_dataset = ISICDataset(df_val, os.path.join(BASE_SAMPLE_DIR, "val"), split="val")
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

    df_test = pd.read_csv(os.path.join(BASE_SAMPLE_DIR, "test", "test.csv"))
    test_dataset = ISICDataset(df_test, os.path.join(BASE_SAMPLE_DIR, "test"), split="test")
    test_loader = DataLoader(
        test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0
    )

    # 2. Initialize Model (Baseline 1)
    model = Baseline1_Standard(num_classes=8).to(device)

    # Simulation: If you don't have weights file, model will use Random Weights to run test code
    weight_path = "exp1_best_weights.pth"
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location=device))
        print("Loaded pre-trained weights.")
    else:
        print("No weights file, running with Random Weights to test pipeline.")

    # 3. Compute Threshold from Validation
    unk_threshold = compute_unk_threshold_softmax(val_loader, model, device)

    # 4. Run Inference on Test and Classify UNK
    y_true, y_pred, y_probs = inference_test_with_unk(test_loader, model, unk_threshold, device)

    # 5. Print results table
    print_evaluation_table(y_true, y_pred, y_probs)


if __name__ == "__main__":
    run_experiment_sample()
