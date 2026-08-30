import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

from config import Config
from models import Baseline1_Standard
from pipeline import get_standard_dataloaders
from utils import compute_class_weights, get_logger, print_evaluation_table, save_checkpoint


# ==========================================
# TRAINING LOOP
# ==========================================
def train_exp1(train_loader, val_loader, epochs=45, device="cuda", k=1.0):
    EXP_NAME = "EXP1_Baseline"
    logger = get_logger(EXP_NAME)
    logger.info("STARTING EXPERIMENT 1 TRAINING (DATA CONTAINS ONLY 8 ID CLASSES)")

    # ---------------------------------------------------------
    # CALCULATE WEIGHTED CROSS-ENTROPY
    # ---------------------------------------------------------
    logger.info(f"Calculating class weights with k={k}...")

    # Extract labels from dataset (pandas df)
    class_cols = train_loader.dataset.class_cols
    all_labels_str = train_loader.dataset.df[class_cols].idxmax(axis=1).tolist()
    all_labels_idx = [Config.CLASS_MAP[label] for label in all_labels_str]

    # Since the train set has no UNK images, class 8 count will automatically be 0 and weight assigned 0.0
    class_counts, weights_tensor = compute_class_weights(all_labels_idx, num_classes=9, k=k)
    weights_tensor = weights_tensor.to(device)

    logger.info("Class Counts in Train set:")
    for name, count in zip(Config.CLASS_NAMES, class_counts):
        logger.info(f"   {name}: {count} samples")

    logger.info(f"Calculated Class Weights: {weights_tensor.cpu().numpy()}")

    # ---------------------------------------------------------
    # INITIALIZE MODEL AND OPTIMIZER
    # ---------------------------------------------------------
    # Keep num_classes=9 for architecture compatibility (the 9th node will not be learned due to weight=0)
    model = Baseline1_Standard(num_classes=9).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY
    )

    best_bal_acc = 0.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for images, labels_str, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]"):
            images = images.to(device)
            labels = torch.tensor([Config.CLASS_MAP[label] for label in labels_str]).to(device)

            optimizer.zero_grad()
            logits = model(images)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # --- VALIDATION PHASE ---
        model.eval()
        val_loss = 0.0

        all_preds = []
        all_trues = []
        all_probs = []

        with torch.no_grad():
            for images, labels_str, _ in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]"):
                images = images.to(device)
                labels = torch.tensor([Config.CLASS_MAP[label] for label in labels_str]).to(device)

                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()

                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                all_trues.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        y_true = np.array(all_trues)
        y_pred = np.array(all_preds)
        y_probs = np.array(all_probs)

        # Calculate Balanced Accuracy
        current_bal_acc = balanced_accuracy_score(y_true, y_pred)

        logger.info(
            f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | Bal Acc (8 Classes): {current_bal_acc:.4f}"
        )

        # SAVE BEST MODEL BASED ON BALANCED ACCURACY
        is_best = current_bal_acc > best_bal_acc
        if is_best:
            best_bal_acc = current_bal_acc
            logger.info(
                f"New record! Balanced Accuracy reached: {best_bal_acc:.4f}. Saving model and printing detailed report..."
            )

            print_evaluation_table(
                y_true, y_pred, y_probs, exp_title="EXPERIMENT 1 - TRADITIONAL", logger=logger
            )

        save_checkpoint(
            model, optimizer, epoch, current_bal_acc, exp_name=EXP_NAME, is_best=is_best
        )

    logger.info("FINISHED EXPERIMENT 1 TRAINING!")


if __name__ == "__main__":
    train_loader, val_loader = get_standard_dataloaders()
    train_exp1(train_loader, val_loader, epochs=Config.EXP1_EPOCHS, device=Config.DEVICE)
