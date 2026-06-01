import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import Config
from pipeline import get_standard_dataloaders, get_test_dataloader
from models import ViT_ViM
from utils import print_evaluation_table


def get_vit_transforms():
    return A.Compose([
        A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),
        A.CenterCrop(224, 224),
        A.Normalize(mean=Config.MEAN, std=Config.STD),
        ToTensorV2()
    ])


def calculate_vim_score(logits, features, vim_params):
    """Tính toán điểm số ViM. Điểm càng thấp càng có khả năng là OOD."""
    # Lấy thông số ViM
    feat_mean = vim_params['feature_mean'].to(features.device)
    principal_vectors = vim_params['principal_vectors'].to(features.device)
    alpha = vim_params['alpha'].to(features.device)

    # 1. Tính Energy của logits (chỉ tính trên 8 ID classes)
    logits_id = logits[:, :8]
    energy = torch.logsumexp(logits_id, dim=1)

    # 2. Tính Residual Norm của Feature
    centered_feat = features - feat_mean
    projection = centered_feat @ principal_vectors @ principal_vectors.T
    residual = centered_feat - projection
    residual_norm = torch.norm(residual, p=2, dim=1)

    # 3. Điểm số ViM cuối cùng
    vim_score = energy - (alpha * residual_norm)
    return vim_score


def compute_unk_threshold_vim(val_loader, model, vim_params, device):
    print("\n⏳ Đang trích xuất ViM Scores từ tập Validation để tìm Threshold...")
    model.eval()
    val_vim_scores = []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(val_loader, desc="Tính toán Threshold"):
            images = images.to(device)
            logits, features = model(images)

            scores = calculate_vim_score(logits, features, vim_params)
            val_vim_scores.extend(scores.cpu().numpy())

    # Tìm ngưỡng tại percentile thứ 5 (5% điểm ViM thấp nhất trên tập ID Val sẽ bị coi là UNK)
    threshold = np.percentile(val_vim_scores, 5)
    print(f"🎯 UNK Threshold (5th Percentile ViM Score): {threshold:.4f}")
    
    # Lưu threshold vào file để App Deploy sử dụng
    import json
    from config import Config
    import os
    threshold_path = os.path.join(Config.CHECKPOINT_DIR, "vim_threshold.json")
    with open(threshold_path, "w") as f:
        json.dump({"threshold": float(threshold)}, f)
    print(f"💾 Đã lưu threshold vào {threshold_path}")
    
    return threshold


def inference_test_with_vim(test_loader, model, vim_params, threshold, device):
    print("\n🚀 Bắt đầu Inference trên tập Test bằng ViM...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(test_loader, desc="Test Inference"):
            images = images.to(device)
            logits, features = model(images)

            # Tính Softmax probability cho 8 lớp ID
            probs_id = F.softmax(logits[:, :8], dim=1)
            max_probs, preds = torch.max(probs_id, dim=1)

            # Tính điểm ViM
            vim_scores = calculate_vim_score(logits, features, vim_params)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = probs_id[i].cpu().numpy().tolist()

                # So sánh ViM Score với Threshold
                if vim_scores[i].item() < threshold:
                    final_pred = 8  # Class 8 là UNK
                    # Cung cấp xác suất giả lập cho UNK để báo cáo (có thể tối ưu thêm)
                    prob_vector.append(1.0)
                else:
                    final_pred = preds[i].item()
                    prob_vector.append(0.0)  # Xác suất UNK là 0

                all_preds.append(final_pred)

                # Chuẩn hóa lại tổng xác suất = 1
                prob_vector = np.array(prob_vector)
                if np.sum(prob_vector) > 0:
                    prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


def run_evaluation():
    print(f"Đang sử dụng thiết bị: {Config.DEVICE}")

    # Tạo Dataloader và override Transform
    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    vit_transform = get_vit_transforms()
    val_loader.dataset.transform = vit_transform
    test_loader.dataset.transform = vit_transform

    model = ViT_ViM(num_classes=9).to(Config.DEVICE)

    EXP_NAME = "EXP4_ViT_ViM"
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_best.pth')
    vim_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_vim_params.pt')

    if os.path.exists(weight_path) and os.path.exists(vim_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        vim_params = torch.load(vim_path, map_location=Config.DEVICE, weights_only=True)
        print("✅ Đã load pre-trained weights và ViM parameters.")
    else:
        raise FileNotFoundError("⚠️ Thiếu file mô hình hoặc file ViM parameters. Hãy chạy train_exp4.py trước.")

    # 1. Lấy threshold từ tập Validation
    unk_threshold = compute_unk_threshold_vim(val_loader, model, vim_params, Config.DEVICE)

    # 2. Chạy trên tập Test
    y_true, y_pred, y_probs = inference_test_with_vim(test_loader, model, vim_params, unk_threshold, Config.DEVICE)

    # 3. In kết quả
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP4 (ViT + ViM)")


if __name__ == "__main__":
    run_evaluation()