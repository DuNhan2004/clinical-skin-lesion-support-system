import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from config import Config
from pipeline import get_standard_dataloaders, get_test_dataloader
from models import Baseline2_MetricLearning
from utils import print_evaluation_table


# ==========================================
# HÀM TÍNH KHOẢNG CÁCH MAHALANOBIS
# ==========================================
def compute_mahalanobis_distance(features, means, precision):
    """
    Tính khoảng cách Mahalanobis từ lô features đến các class.
    Công thức: d(x, mu) = sqrt((x - mu)^T * Precision * (x - mu))
    """
    B = features.shape[0]
    num_classes = means.shape[0]
    distances = torch.zeros((B, num_classes), device=features.device)

    for c in range(num_classes):
        delta = features - means[c]  # (Batch_Size, 1024)

        # (Delta @ Precision) * Delta -> Bình phương khoảng cách Mahalanobis
        dist_sq = torch.sum((delta @ precision) * delta, dim=1)

        # Căn bậc 2, kẹp min=1e-8 để tránh số âm do nhiễu floating-point
        distances[:, c] = torch.sqrt(torch.clamp(dist_sq, min=1e-8))

    return distances


# ==========================================
# HÀM QUÉT TÌM NGƯỠNG TỪ VALIDATION (CHỈ DÙNG ID DATA)
# ==========================================
def compute_unk_threshold_mahalanobis(val_loader, model, means, precision, device):
    print("\n⏳ Đang quét tập Validation để xác định ngưỡng OOD (Threshold)...")
    model.eval()
    val_id_min_distances = []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(val_loader, desc="Validation Scan"):
            images = images.to(device)
            labels = np.array([Config.CLASS_MAP[l] for l in labels_str])
            features, _ = model(images)

            distances = compute_mahalanobis_distance(features, means, precision)
            min_dist, _ = torch.min(distances, dim=1)

            # Lọc để chỉ lấy dữ liệu thuộc 8 ID Classes (0->7) xây dựng ngưỡng
            id_mask = labels < 8
            if id_mask.sum() > 0:
                val_id_min_distances.extend(min_dist[id_mask].cpu().numpy())

    # Lấy bách phân vị 95 (Chỉ 5% dữ liệu ID bị từ chối oan)
    threshold = np.percentile(val_id_min_distances, 95)
    print(f"🎯 UNK Threshold (95th Percentile ID Mahalanobis Distance): {threshold:.4f}")
    return threshold


# ==========================================
# INFERENCE & PSEUDO-PROBABILITY (TEST SET)
# ==========================================
def inference_test_with_unk_mahalanobis(test_loader, model, means, precision, threshold, device):
    print("\n🚀 Bắt đầu Inference trên tập Test bằng Mahalanobis...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            features, _ = model(images)

            # 1. Khoảng cách Mahalanobis
            distances = compute_mahalanobis_distance(features, means, precision)
            min_dist, preds = torch.min(distances, dim=1)

            # 2. Tạo Pseudo-Probabilities qua phân phối Softmax âm (Áp dụng cho 8 ID class)
            pseudo_probs = F.softmax(-distances, dim=1)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = pseudo_probs[i].cpu().numpy().tolist()
                dist_val = min_dist[i].item()

                # 3. Phân biệt ID và OOD
                if dist_val > threshold:
                    final_pred = 8  # Vượt qua ngưỡng -> Phân loại vào UNK (OOD)
                    # Xác suất UNK giả định bằng tỉ lệ sai lệch
                    unk_prob = min(1.0, 1.0 - (threshold / dist_val))
                else:
                    final_pred = preds[i].item()  # Dưới ngưỡng -> Giữ nhãn ID
                    unk_prob = 0.0

                all_preds.append(final_pred)

                # Cập nhật Vector để phản ánh số lượng classes = 9
                prob_vector.append(unk_prob)
                prob_vector = np.array(prob_vector)

                # Chuẩn hóa để tổng 9 Classes = 1.0
                prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


# ==========================================
# MAIN EXECUTION
# ==========================================
def run_evaluation_mahalanobis():
    print(f"Sử dụng thiết bị: {Config.DEVICE}")

    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    margin_tune = Config.EXP2_MARGIN
    model = Baseline2_MetricLearning(num_classes=9, feat_dim=1024).to(Config.DEVICE)

    weight_path = os.path.join(Config.CHECKPOINT_DIR, f'EXP2_Metric_Margin_{margin_tune}_best.pth')
    stats_path = os.path.join(Config.CHECKPOINT_DIR, f'mahalanobis_stats_margin_{margin_tune}.pt')

    if os.path.exists(weight_path) and os.path.exists(stats_path):
        # Nạp Model
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])

        # Nạp Parameters Mahalanobis
        stats = torch.load(stats_path, map_location=Config.DEVICE, weights_only=True)
        means = stats['means'].to(Config.DEVICE)
        precision = stats['precision'].to(Config.DEVICE)
        print("✅ Đã Load thành công Model Weights và Mahalanobis Parameters (Means & Precision Matrix).")
    else:
        print("⚠️ Không tìm thấy files! Bạn phải chạy train_exp2_mahalanobis.py trước!")
        return

    # 1. Xác định mức ngưỡng UNK
    threshold = compute_unk_threshold_mahalanobis(val_loader, model, means, precision, Config.DEVICE)

    # 2. Xử lý suy luận trên Test Data
    y_true, y_pred, y_probs = inference_test_with_unk_mahalanobis(
        test_loader, model, means, precision, threshold, Config.DEVICE
    )

    # 3. Kết xuất bảng
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="OOD DETECTION - MAHALANOBIS DISTANCE")


if __name__ == "__main__":
    run_evaluation_mahalanobis()