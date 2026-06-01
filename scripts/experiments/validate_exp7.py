import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from config import Config
from pipeline import get_standard_dataloaders, get_test_dataloader
from models import ViT_384_MultiLabel_ViM
from utils import print_evaluation_table
from scripts.experiments.validate_exp5 import get_vit_384_transforms, calculate_vim_score

def compute_unk_threshold_vim_exp7(val_loader, model, vim_params, device):
    print("\n⏳ Đang trích xuất ViM Scores từ tập Validation để tìm Threshold...")
    model.eval()
    val_vim_scores = []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(val_loader, desc="Tính toán Threshold"):
            images = images.to(device)
            logits_cls, _, cls_feature = model(images)
            
            # Tính ViM từ logits đa lớp và vector đặc trưng CLS
            scores = calculate_vim_score(logits_cls, cls_feature, vim_params)
            val_vim_scores.extend(scores.cpu().numpy())

    threshold = np.percentile(val_vim_scores, 5)
    print(f"🎯 UNK Threshold (5th Percentile ViM Score): {threshold:.4f}")
    return threshold

def inference_test_exp7(test_loader, model, vim_params, threshold, device):
    print("\n🚀 Bắt đầu Inference kết hợp Fusion Multi-Label và ViM...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(test_loader, desc="Test Inference"):
            images = images.to(device)
            logits_cls, logits_ml, cls_feature = model(images)

            # --- BƯỚC 1: DUNG HỢP XÁC SUẤT (FUSION) ---
            probs_cls = F.softmax(logits_cls[:, :8], dim=1)
            probs_ml = torch.sigmoid(logits_ml[:, :8])
            
            fused_probs_8 = 1.0 - (1.0 - probs_cls) * (1.0 - probs_ml)
            prob_unk = torch.prod(1.0 - (probs_cls * probs_ml), dim=1, keepdim=True)
            
            fused_probs = torch.cat([fused_probs_8, prob_unk], dim=1)
            fused_probs = fused_probs / fused_probs.sum(dim=1, keepdim=True) # Normalize
            
            max_probs, preds = torch.max(fused_probs, dim=1)

            # --- BƯỚC 2: RÀO CHẮN VIM ---
            vim_scores = calculate_vim_score(logits_cls, cls_feature, vim_params)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = fused_probs[i].cpu().numpy()

                # Nếu điểm ViM văng ra khỏi phân phối (OOD), ép kết quả về UNK (Nhãn 8)
                if vim_scores[i].item() < threshold:
                    final_pred = 8
                    # Ép xác suất UNK lên cao nhất để metric tính chính xác
                    prob_vector = np.zeros(9)
                    prob_vector[8] = 1.0
                else:
                    final_pred = preds[i].item()

                all_preds.append(final_pred)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)

def run_evaluation_exp7():
    print(f"Đang sử dụng thiết bị: {Config.DEVICE}")

    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    vit_transform = get_vit_384_transforms()
    val_loader.dataset.transform = vit_transform
    test_loader.dataset.transform = vit_transform

    model = ViT_384_MultiLabel_ViM(num_classes=9).to(Config.DEVICE)

    EXP_NAME = "EXP7_ViT_384_MultiLabel"
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_best.pth')
    vim_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_vim_params.pt')

    if os.path.exists(weight_path) and os.path.exists(vim_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        vim_params = torch.load(vim_path, map_location=Config.DEVICE, weights_only=False)
        print("✅ Đã load pre-trained weights và ViM parameters cho EXP7.")
    else:
        raise FileNotFoundError("⚠️ Thiếu file weights hoặc ViM params. Chạy train_exp7.py trước.")

    unk_threshold = compute_unk_threshold_vim_exp7(val_loader, model, vim_params, Config.DEVICE)
    y_true, y_pred, y_probs = inference_test_exp7(test_loader, model, vim_params, unk_threshold, Config.DEVICE)
    
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP7 (Multi-Label + ViM)")

if __name__ == "__main__":
    run_evaluation_exp7()
