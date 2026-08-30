import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import albumentations as A
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

from config import Config
from models import ViT_ViM
from pipeline import get_standard_dataloaders
from utils import compute_class_weights, get_logger, save_checkpoint


# ==========================================
# CUSTOM VIT TRANSFORMS
# ==========================================
def get_vit_transforms():
    """Crop 384x384 down to center 224x224 for ViT input"""
    return A.Compose(
        [
            A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),  # 384x384
            A.CenterCrop(224, 224),  # Crop to 224x224
            A.Normalize(mean=Config.MEAN, std=Config.STD),
            ToTensorV2(),
        ]
    )


# ==========================================
# EXTRACT VIM PARAMETERS
# ==========================================
def compute_vim_parameters(model, train_loader, device, logger):
    logger.info("Calculating ViM parameters (Principal Subspace & Alpha) from Train set...")
    model.eval()
    all_features = []
    all_logits = []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(train_loader, desc="Extracting Train Features"):
            # Filter out UNK class if it sneaks in
            valid_idx = [
                index for index, label in enumerate(labels_str) if Config.CLASS_MAP[label] != 8
            ]
            if not valid_idx:
                continue

            images = images[valid_idx].to(device)
            logits, features = model(images)

            # Only take logits of 8 ID classes
            logits = logits[:, :8]

            all_features.append(features.cpu())
            all_logits.append(logits.cpu())

    features = torch.cat(all_features, dim=0)  # [N, D]
    logits = torch.cat(all_logits, dim=0)  # [N, 8]

    # 1. Calculate Mean Feature
    feature_mean = features.mean(dim=0)
    centered_features = features - feature_mean

    # 2. PCA using SVD to find Principal Subspace
    logger.info("Analyzing PCA (SVD)...")
    U, S, V = torch.pca_lowrank(centered_features, q=512)  # Keep 512 principal dimensions for ViT-Base
    principal_vectors = V  # [D, 512]

    # 3. Calculate Residuals (orthogonal x)
    projection = centered_features @ principal_vectors @ principal_vectors.T
    residuals = centered_features - projection
    residual_norms = torch.norm(residuals, p=2, dim=1)

    # 4. Calculate Energy of Logits
    energies = torch.logsumexp(logits, dim=1)

    # 5. Calculate Alpha
    alpha = energies.std() / residual_norms.std()
    logger.info(f"Done calculating! Alpha = {alpha.item():.4f}")

    return {"feature_mean": feature_mean, "principal_vectors": principal_vectors, "alpha": alpha}


# ==========================================
# TRAINING LOOP
# ==========================================
def train_exp4(train_loader, val_loader, epochs=45, device="cuda", k=1.0):
    EXP_NAME = "EXP4_ViT_ViM"
    logger = get_logger(EXP_NAME)
    logger.info("STARTING EXPERIMENT 4 TRAINING (ViT DINO + ViM)")

    # Apply specific Transform for ViT
    train_loader.dataset.transform = get_vit_transforms()
    val_loader.dataset.transform = get_vit_transforms()

    # Calculate weights
    class_cols = train_loader.dataset.class_cols
    all_labels_str = train_loader.dataset.df[class_cols].idxmax(axis=1).tolist()
    all_labels_idx = [Config.CLASS_MAP[label] for label in all_labels_str]
    class_counts, weights_tensor = compute_class_weights(all_labels_idx, num_classes=9, k=k)
    weights_tensor = weights_tensor.to(device)

    model = ViT_ViM(num_classes=9).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-5, weight_decay=Config.WEIGHT_DECAY
    )  # Smaller LR for ViT

    best_bal_acc = 0.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for images, labels_str, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]"):
            images = images.to(device)
            labels = torch.tensor([Config.CLASS_MAP[label] for label in labels_str]).to(device)

            optimizer.zero_grad()
            logits, _ = model(images)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # --- VALIDATION PHASE ---
        model.eval()
        val_loss = 0.0
        all_preds, all_trues, all_probs = [], [], []

        with torch.no_grad():
            for images, labels_str, _ in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]"):
                images = images.to(device)
                labels = torch.tensor([Config.CLASS_MAP[label] for label in labels_str]).to(device)

                logits, _ = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()

                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                all_trues.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        current_bal_acc = balanced_accuracy_score(all_trues, all_preds)

        logger.info(
            f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | Bal Acc: {current_bal_acc:.4f}"
        )

        is_best = current_bal_acc > best_bal_acc
        if is_best:
            best_bal_acc = current_bal_acc
            logger.info("New record! Saving model...")
            save_checkpoint(
                model, optimizer, epoch, current_bal_acc, exp_name=EXP_NAME, is_best=is_best
            )

    # --- POST-PROCESSING: CALCULATE ViM WITH BEST MODEL ---
    logger.info("Loading Best Model again to calculate ViM parameters...")
    best_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_best.pth")
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Re-enable shuffle = False on train_loader if needed, but default DataLoader is fine
    vim_params = compute_vim_parameters(model, train_loader, device, logger)

    vim_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_vim_params.pt")
    torch.save(vim_params, vim_path)
    logger.info(f"Saved ViM params at: {vim_path}")
    logger.info("FINISHED EXPERIMENT 4 TRAINING!")


if __name__ == "__main__":
    train_loader, val_loader = get_standard_dataloaders()
    train_exp4(train_loader, val_loader, epochs=Config.EXP1_EPOCHS, device=Config.DEVICE)
