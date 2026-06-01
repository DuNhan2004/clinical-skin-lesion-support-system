import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from config import Config
from pipeline import get_standard_dataloaders, get_test_dataloader
from models import Baseline2_MetricLearning
from utils import print_evaluation_table


# ==========================================
# 1. HÀM TÌM THRESHOLD CHO UNK (DỰA TRÊN EUCLIDEAN)
# ==========================================
def compute_unk_threshold_euclidean(val_loader, model, centroids, device):
    """Quét tập Validation để lấy 95th Percentile của Khoảng cách gần nhất"""
    print("\n⏳ Đang trích xuất Euclidean Distances từ tập Validation...")
    model.eval()
    val_min_distances = []

    with torch.no_grad():
        for images, _, _ in val_loader:
            images = images.to(device)
            features, _ = model(images)

            # Tính khoảng cách từ batch tới 8 tâm
            distances = torch.cdist(features, centroids, p=2.0)

            # Lấy khoảng cách nhỏ nhất (khoảng cách tới lớp dự đoán)
            min_dist, _ = torch.min(distances, dim=1)
            val_min_distances.extend(min_dist.cpu().numpy())

    # Ngưỡng là Bách phân vị thứ 95 (Chỉ 5% dữ liệu Val xa hơn mức này)
    # threshold = np.percentile(val_min_distances, 95)
    # print(f"🎯 UNK Threshold (95th Percentile Distance): {threshold:.4f}")
    # return threshold
    return 0.0


# ==========================================
# 3. HÀM INFERENCE CHO TEST SET (EUCLIDEAN -> PROBABILITY)
# ==========================================
def inference_test_with_unk_euclidean(test_loader, model, centroids, threshold, device):
    print("\n🚀 Bắt đầu Inference trên tập Test...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in test_loader:
            images = images.to(device)
            features, _ = model(images)

            # Tính khoảng cách Euclidean
            distances = torch.cdist(features, centroids, p=2.0)
            min_dist, preds = torch.min(distances, dim=1)

            # Chuyển đổi Distance thành Pseudo-Probability bằng Softmax âm
            # (Khoảng cách càng nhỏ -> Xác suất càng cao)
            pseudo_probs = F.softmax(-distances, dim=1)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = pseudo_probs[i].cpu().numpy().tolist()
                dist_val = min_dist[i].item()

                # --- LOGIC PHÁT HIỆN UNK BẰNG DISTANCE ---
                # if dist_val > threshold:
                #     final_pred = 8  # Gắn nhãn UNK
                #     # Nếu khoảng cách lớn hơn ngưỡng, xác suất là UNK càng cao
                #     # Dùng tỷ lệ chênh lệch để mô phỏng probability
                #     unk_prob = min(1.0, 1.0 - (threshold / dist_val))
                # else:
                #     final_pred = preds[i].item()
                #     unk_prob = 0.0

                final_pred = preds[i].item()
                all_preds.append(final_pred)
                # prob_vector.append(unk_prob)

                # Chuẩn hóa lại tổng xác suất 9 lớp = 1.0 (Đã có 9 lớp do num_classes=9)
                prob_vector = np.array(prob_vector)
                # prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


# ==========================================
# 4. MAIN RUNNER (EXP 2)
# ==========================================
def run_evaluation_exp2():
    print(f"Đang sử dụng thiết bị: {Config.DEVICE}")

    # Load Data
    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    # 1. Khởi tạo Model & Centroids
    margin_tune = Config.EXP2_MARGIN
    model = Baseline2_MetricLearning(num_classes=9, feat_dim=1024).to(Config.DEVICE)
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f'EXP2_Metric_Margin_{margin_tune}_best.pth')
    centroid_path = os.path.join(Config.CHECKPOINT_DIR, f'centroids_margin_{margin_tune}.pt')

    if os.path.exists(weight_path) and os.path.exists(centroid_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        centroids = torch.load(centroid_path, map_location=Config.DEVICE, weights_only=True)
        print("✅ Đã load pre-trained weights và Centroids.")
    else:
        print("⚠️ Không tìm thấy file weights hoặc centroids. Hãy chắc chắn bạn đã chạy train_exp2.py trước!")
        return

    # 2. Chạy Evaluation Pipeline
    # unk_threshold = compute_unk_threshold_euclidean(val_loader, model, centroids, Config.DEVICE)
    unk_threshold = 0.0
    y_true, y_pred, y_probs = inference_test_with_unk_euclidean(test_loader, model, centroids, unk_threshold, Config.DEVICE)
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP2")


if __name__ == "__main__":
    run_evaluation_exp2()