import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

from config import Config
from models import ViT_384_MultiLabel_ViM
from pipeline import get_standard_dataloaders
from scripts.experiments.train_exp5 import compute_vim_parameters, get_vit_384_transforms
from utils import compute_class_weights, get_logger, save_checkpoint


def calculate_bce_pos_weights(class_counts, num_classes):
    """Calculate pos_weight for BCE: N_negative / N_positive"""
    total_samples = sum(class_counts)
    pos_weights = []
    for count in class_counts:
        if count == 0:
            pos_weights.append(1.0)
        else:
            neg_count = total_samples - count
            pos_weights.append(neg_count / count)
    return torch.tensor(pos_weights, dtype=torch.float32)


def train_exp7(train_loader, val_loader, epochs=45, device="cuda", k=1.0):
    EXP_NAME = "EXP7_ViT_384_MultiLabel"
    logger = get_logger(EXP_NAME)
    logger.info("START TRAINING EXPERIMENT 7 (Multi-Label Attention Head)")

    train_loader.dataset.transform = get_vit_384_transforms()
    val_loader.dataset.transform = get_vit_384_transforms()

    class_cols = train_loader.dataset.class_cols
    all_labels_str = train_loader.dataset.df[class_cols].idxmax(axis=1).tolist()
    all_labels_idx = [Config.CLASS_MAP[label] for label in all_labels_str]

    # 1. Weights for Cross-Entropy (Multi-class)
    class_counts, weights_tensor_ce = compute_class_weights(all_labels_idx, num_classes=9, k=k)
    weights_tensor_ce = weights_tensor_ce.to(device)

    # 2. Weights for Binary Cross-Entropy (Multi-label)
    pos_weights_bce = calculate_bce_pos_weights(class_counts, num_classes=9).to(device)

    model = ViT_384_MultiLabel_ViM(num_classes=9).to(device)

    # Initialize 2 Loss functions
    criterion_ce = nn.CrossEntropyLoss(weight=weights_tensor_ce, label_smoothing=0.1)
    criterion_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weights_bce)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=Config.WEIGHT_DECAY)

    best_bal_acc = 0.0
    alpha_initial = getattr(Config, "EXP7_ALPHA", 1.0)

    for epoch in range(epochs):
        # Fine-tune the decreasing alpha coefficient (Linear decay) so the model gradually focuses on CE Loss
        # Gradually decrease from alpha_initial to 0.1 at the final epoch
        alpha = alpha_initial * (1.0 - epoch / epochs)
        alpha = max(0.1, alpha)

        model.train()
        train_loss, train_loss_ce, train_loss_bce = 0.0, 0.0, 0.0

        for images, labels_str, _ in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train] (Alpha: {alpha:.2f})"
        ):
            images = images.to(device)
            labels = torch.tensor([Config.CLASS_MAP[label] for label in labels_str]).to(device)
            # Convert labels to one-hot for BCE
            labels_onehot = F.one_hot(labels, num_classes=9).float()

            optimizer.zero_grad()
            logits_cls, logits_ml, _ = model(images)

            # Calculate combined Loss
            loss_ce = criterion_ce(logits_cls, labels)
            loss_bce = criterion_bce(logits_ml, labels_onehot)
            loss = loss_ce + alpha * loss_bce

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_loss_ce += loss_ce.item()
            train_loss_bce += loss_bce.item()

        # --- VALIDATION ---
        model.eval()
        val_loss = 0.0
        all_preds, all_trues, all_probs = [], [], []

        with torch.no_grad():
            for images, labels_str, _ in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]"):
                images = images.to(device)
                labels = torch.tensor([Config.CLASS_MAP[label] for label in labels_str]).to(device)
                labels_onehot = F.one_hot(labels, num_classes=9).float()

                logits_cls, logits_ml, _ = model(images)

                v_loss_ce = criterion_ce(logits_cls, labels)
                v_loss_bce = criterion_bce(logits_ml, labels_onehot)
                v_loss = v_loss_ce + alpha * v_loss_bce
                val_loss += v_loss.item()

                # Fuse results to calculate Balanced Acc on Val set
                probs_cls = F.softmax(logits_cls[:, :8], dim=1)
                probs_ml = torch.sigmoid(logits_ml[:, :8])

                fused_probs_8 = 1.0 - (1.0 - probs_cls) * (1.0 - probs_ml)
                prob_unk = torch.prod(1.0 - (probs_cls * probs_ml), dim=1, keepdim=True)

                fused_probs = torch.cat([fused_probs_8, prob_unk], dim=1)
                fused_probs = fused_probs / fused_probs.sum(dim=1, keepdim=True)

                preds = torch.argmax(fused_probs, dim=1)

                all_trues.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(fused_probs.cpu().numpy())

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        current_bal_acc = balanced_accuracy_score(all_trues, all_preds)

        logger.info(
            f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train:.4f} (CE:{train_loss_ce / len(train_loader):.4f}, BCE:{train_loss_bce / len(train_loader):.4f}) | Val Loss: {avg_val:.4f} | Bal Acc: {current_bal_acc:.4f} | Alpha: {alpha:.2f}"
        )

        is_best = current_bal_acc > best_bal_acc
        if is_best:
            best_bal_acc = current_bal_acc
            logger.info("New record! Saving model...")
            save_checkpoint(
                model, optimizer, epoch, current_bal_acc, exp_name=EXP_NAME, is_best=is_best
            )

    # --- ViM POST-PROCESSING ---
    # In this model, we still use cls_feature as input for the compute_vim_parameters function to create 2 OOD protection layers
    logger.info("Reloading Best Model to calculate ViM parameters...")
    best_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_best.pth")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Temporarily override the forward method to be compatible with compute_vim_parameters (only returning logits_cls and cls_feature)
    original_forward = model.forward
    model.forward = lambda x: (original_forward(x)[0], original_forward(x)[2])

    vim_params = compute_vim_parameters(model, train_loader, device, logger)

    model.forward = original_forward  # Restore

    vim_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_vim_params.pt")
    torch.save(vim_params, vim_path)
    logger.info(f"Saved ViM params at: {vim_path}")


if __name__ == "__main__":
    train_loader, val_loader = get_standard_dataloaders()
    train_exp7(
        train_loader, val_loader, epochs=getattr(Config, "EXP7_EPOCHS", 25), device=Config.DEVICE
    )
