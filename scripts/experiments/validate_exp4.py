import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import albumentations as A
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from config import Config
from models import ViT_ViM
from pipeline import get_standard_dataloaders, get_test_dataloader
from utils import print_evaluation_table


def get_vit_transforms():
    return A.Compose(
        [
            A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),
            A.CenterCrop(224, 224),
            A.Normalize(mean=Config.MEAN, std=Config.STD),
            ToTensorV2(),
        ]
    )


def calculate_vim_score(logits, features, vim_params):
    """Calculate ViM score. Lower score means higher probability of being OOD."""
    # Get ViM parameters
    feat_mean = vim_params["feature_mean"].to(features.device)
    principal_vectors = vim_params["principal_vectors"].to(features.device)
    alpha = vim_params["alpha"].to(features.device)

    # 1. Calculate Energy of logits (only on 8 ID classes)
    logits_id = logits[:, :8]
    energy = torch.logsumexp(logits_id, dim=1)

    # 2. Calculate Residual Norm of Feature
    centered_feat = features - feat_mean
    projection = centered_feat @ principal_vectors @ principal_vectors.T
    residual = centered_feat - projection
    residual_norm = torch.norm(residual, p=2, dim=1)

    # 3. Final ViM score
    vim_score = energy - (alpha * residual_norm)
    return vim_score


def compute_unk_threshold_vim(val_loader, model, vim_params, device):
    print("\nExtracting ViM Scores from Validation set to find Threshold...")
    model.eval()
    val_vim_scores = []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(val_loader, desc="Calculating Threshold"):
            images = images.to(device)
            logits, features = model(images)

            scores = calculate_vim_score(logits, features, vim_params)
            val_vim_scores.extend(scores.cpu().numpy())

    # Find threshold at 5th percentile (lowest 5% ViM scores on ID Val set will be considered UNK)
    threshold = np.percentile(val_vim_scores, 5)
    print(f"UNK Threshold (5th Percentile ViM Score): {threshold:.4f}")

    # Save threshold to file for App Deploy to use
    import json
    import os

    from config import Config

    threshold_path = os.path.join(Config.CHECKPOINT_DIR, "vim_threshold.json")
    with open(threshold_path, "w") as f:
        json.dump({"threshold": float(threshold)}, f)
    print(f"Saved threshold to {threshold_path}")

    return threshold


def inference_test_with_vim(test_loader, model, vim_params, threshold, device):
    print("\nStarting Inference on Test set using ViM...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(test_loader, desc="Test Inference"):
            images = images.to(device)
            logits, features = model(images)

            # Calculate Softmax probability for 8 ID classes
            probs_id = F.softmax(logits[:, :8], dim=1)
            max_probs, preds = torch.max(probs_id, dim=1)

            # Calculate ViM score
            vim_scores = calculate_vim_score(logits, features, vim_params)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = probs_id[i].cpu().numpy().tolist()

                # Compare ViM Score with Threshold
                if vim_scores[i].item() < threshold:
                    final_pred = 8  # Class 8 is UNK
                    # Provide dummy probability for UNK for reporting (can be further optimized)
                    prob_vector.append(1.0)
                else:
                    final_pred = preds[i].item()
                    prob_vector.append(0.0)  # UNK probability is 0

                all_preds.append(final_pred)

                # Re-normalize total probability = 1
                prob_vector = np.array(prob_vector)
                if np.sum(prob_vector) > 0:
                    prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


def run_evaluation():
    print(f"Using device: {Config.DEVICE}")

    # Create Dataloader and override Transform
    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    vit_transform = get_vit_transforms()
    val_loader.dataset.transform = vit_transform
    test_loader.dataset.transform = vit_transform

    model = ViT_ViM(num_classes=9).to(Config.DEVICE)

    EXP_NAME = "EXP4_ViT_ViM"
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_best.pth")
    vim_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_vim_params.pt")

    if os.path.exists(weight_path) and os.path.exists(vim_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        vim_params = torch.load(vim_path, map_location=Config.DEVICE, weights_only=True)
        print("Loaded pre-trained weights and ViM parameters.")
    else:
        raise FileNotFoundError(
            "Missing model file or ViM parameters file. Please run train_exp4.py first."
        )

    # 1. Get threshold from Validation set
    unk_threshold = compute_unk_threshold_vim(val_loader, model, vim_params, Config.DEVICE)

    # 2. Run on Test set
    y_true, y_pred, y_probs = inference_test_with_vim(
        test_loader, model, vim_params, unk_threshold, Config.DEVICE
    )

    # 3. Print results
    print_evaluation_table(
        y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP4 (ViT + ViM)"
    )


if __name__ == "__main__":
    run_evaluation()
