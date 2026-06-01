import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score

from config import Config
from pipeline import get_standard_dataloaders, get_test_dataloader
from models import Baseline1_Standard
from utils import print_evaluation_table


# ==========================================
# 1. HÀM TÌM THRESHOLD CHO UNK (TỪ TẬP VAL)
# ==========================================
def compute_unk_threshold_softmax(val_loader, model, device):
    print("\n⏳ Đang trích xuất Softmax Scores từ tập Validation (Chỉ 8 ID Classes)...")
    model.eval()
    val_scores = []

    with torch.no_grad():
        for images, _, _ in tqdm(val_loader, desc="Scanning Validation"):
            images = images.to(device)
            logits = model(images)

            # Chỉ lấy 8 node đầu tiên (ID classes) vì node số 9 chưa được train
            probs = F.softmax(logits[:, :8], dim=1)

            # Lấy xác suất lớn nhất (Maximum Softmax Probability)
            max_probs, _ = torch.max(probs, dim=1)
            val_scores.extend(max_probs.cpu().numpy())

    # Ngưỡng là Bách phân vị thứ 5 (Tức là chỉ 5% dữ liệu ID bị từ chối/nhận nhầm là OOD)
    threshold = np.percentile(val_scores, 5)
    print(f"🎯 UNK Threshold (5th Percentile MSP): {threshold:.4f}")
    return threshold


# ==========================================
# 3. HÀM INFERENCE CHO TEST SET
# ==========================================
def inference_test_with_unk(test_loader, model, threshold, device):
    print("\n🚀 Bắt đầu Inference trên tập Test (Bao gồm cả UNK)...")
    model.eval()
    all_preds, all_trues, all_probs = [], [], []

    with torch.no_grad():
        for images, labels_str, _ in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            logits = model(images)

            # Chỉ tính Softmax trên 8 ID classes
            id_probs = F.softmax(logits[:, :8], dim=1)
            max_probs, preds = torch.max(id_probs, dim=1)

            # Tạo sẵn cột số 0 cho lớp thứ 9 (UNK)
            zero_col = torch.zeros((id_probs.shape[0], 1), device=device)
            full_probs = torch.cat([id_probs, zero_col], dim=1)

            for i in range(len(preds)):
                true_idx = Config.CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = full_probs[i].cpu().numpy()
                max_p = max_probs[i].item()

                # --- LOGIC PHÁT HIỆN OOD ---
                if max_p < threshold:
                    final_pred = 8  # Độ tự tin thấp -> Dự đoán là UNK
                    # Ước lượng xác suất UNK (tỷ lệ nghịch với max_p)
                    unk_prob = 1.0 - max_p
                else:
                    final_pred = preds[i].item()  # Độ tự tin cao -> Giữ nguyên nhãn ID
                    unk_prob = 0.0

                all_preds.append(final_pred)

                # Ghi đè xác suất UNK vào index 8 của vector
                prob_vector[8] = unk_prob

                # Chuẩn hóa lại để tổng 9 lớp bằng 1.0
                prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


# ==========================================
# 4. MAIN RUNNER
# ==========================================
def run_evaluation():
    print(f"Đang sử dụng thiết bị: {Config.DEVICE}")

    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    model = Baseline1_Standard(num_classes=9).to(Config.DEVICE)

    weight_path = os.path.join(Config.CHECKPOINT_DIR, 'EXP1_Baseline_best.pth')

    if os.path.exists(weight_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ Đã load pre-trained weights.")
    else:
        print("⚠️ Chưa có file weights, đang chạy bằng Random Weights. Vui lòng train trước!")
        return

    # 1. Tìm ngưỡng Threshold từ Validation
    unk_threshold = compute_unk_threshold_softmax(val_loader, model, Config.DEVICE)

    # 2. Suy luận trên tập Test
    y_true, y_pred, y_probs = inference_test_with_unk(test_loader, model, unk_threshold, Config.DEVICE)

    # 3. In kết quả
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP1 (MSP OOD DETECTION)")


if __name__ == "__main__":
    run_evaluation()