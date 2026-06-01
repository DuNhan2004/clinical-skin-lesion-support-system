import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from models import ViT_384_CrossAtt_ViM  # <--- GỌI MODEL MỚI
from config import Config
from pipeline import get_standard_dataloaders
from scripts.experiments.train_exp5 import get_vit_384_transforms, compute_vim_parameters  # Tái sử dụng hàm
from utils import get_logger, save_checkpoint, compute_class_weights

def train_exp6(train_loader, val_loader, epochs=45, device='cuda', k=1.0):
    EXP_NAME = "EXP6_ViT_384_CrossAtt_ViM"  # <--- TÊN MỚI
    logger = get_logger(EXP_NAME)
    logger.info("🚀 BẮT ĐẦU HUẤN LUYỆN EXPERIMENT 6 (Cross-Layer Attention + ViM)")

    train_loader.dataset.transform = get_vit_384_transforms()
    val_loader.dataset.transform = get_vit_384_transforms()

    class_cols = train_loader.dataset.class_cols
    all_labels_str = train_loader.dataset.df[class_cols].idxmax(axis=1).tolist()
    all_labels_idx = [Config.CLASS_MAP[l] for l in all_labels_str]
    class_counts, weights_tensor = compute_class_weights(all_labels_idx, num_classes=9, k=k)
    weights_tensor = weights_tensor.to(device)

    # KHỞI TẠO MODEL MỚI
    model = ViT_384_CrossAtt_ViM(num_classes=9, shallow_layer=3, deep_layer=10).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=Config.WEIGHT_DECAY)

    best_bal_acc = 0.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for images, labels_str, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]"):
            images = images.to(device)
            labels = torch.tensor([Config.CLASS_MAP[l] for l in labels_str]).to(device)

            optimizer.zero_grad()
            logits, _ = model(images)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        all_preds, all_trues, all_probs = [], [], []

        with torch.no_grad():
            for images, labels_str, _ in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]"):
                images = images.to(device)
                labels = torch.tensor([Config.CLASS_MAP[l] for l in labels_str]).to(device)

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

        logger.info(f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | Bal Acc: {current_bal_acc:.4f}")

        is_best = current_bal_acc > best_bal_acc
        if is_best:
            best_bal_acc = current_bal_acc
            logger.info("✨ Kỷ lục mới! Đang lưu mô hình...")
            save_checkpoint(model, optimizer, epoch, current_bal_acc, exp_name=EXP_NAME, is_best=is_best)

    # --- HẬU KỲ ViM ---
    logger.info("🔄 Đang load lại Best Model để tính toán ViM parameters...")
    best_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_best.pth")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Tái sử dụng hàm compute_vim_parameters từ exp5
    vim_params = compute_vim_parameters(model, train_loader, device, logger)

    vim_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_vim_params.pt")
    torch.save(vim_params, vim_path)
    logger.info(f"💾 Đã lưu ViM params tại: {vim_path}")

if __name__ == "__main__":
    train_loader, val_loader = get_standard_dataloaders()
    # Chạy config mới
    train_exp6(train_loader, val_loader, epochs=getattr(Config, 'EXP6_EPOCHS', 25), device=Config.DEVICE)
