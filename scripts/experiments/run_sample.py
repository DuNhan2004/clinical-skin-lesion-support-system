import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix, confusion_matrix, roc_auc_score, average_precision_score, \
    balanced_accuracy_score

# Import từ các file của bạn (giả định bạn lưu các class vào file tương ứng)
from pipeline import ISICDataset, Config
from models import Baseline1_Standard

# Định nghĩa map lớp (Bao gồm cả UNK)
CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
CLASS_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}


# ==========================================
# HÀM IN BẢNG ĐÁNH GIÁ (EVALUATION METRICS)
# ==========================================
def print_evaluation_table(y_true, y_pred, y_probs):
    print("\n" + "=" * 80)
    print("📊 BÁO CÁO KẾT QUẢ ĐÁNH GIÁ (EVALUATION METRICS)")
    print("=" * 80)

    # Balanced Accuracy
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    print(f"Balanced Multiclass Accuracy: {bal_acc:.4f} (Mean Recall)\n")

    # Tính TP, TN, FP, FN cho từng lớp
    mcm = multilabel_confusion_matrix(y_true, y_pred, labels=np.arange(9))

    metrics = []
    for idx, name in enumerate(CLASS_NAMES):
        tn, fp, fn, tp = mcm[idx].ravel()
        support = tp + fn

        # Xử lý chia cho 0
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        # Xử lý AUC và Avg Prec
        try:
            auc = roc_auc_score((y_true == idx).astype(int), y_probs[:, idx])
            ap = average_precision_score((y_true == idx).astype(int), y_probs[:, idx])
        except ValueError:
            auc, ap = np.nan, np.nan  # Gặp lỗi nếu batch quá nhỏ không có đủ class

        metrics.append([
            name, float(support), auc, ap, acc, sens, spec, ppv, npv, dice
        ])

    # Tạo DataFrame in cho đẹp
    df = pd.DataFrame(metrics,
                      columns=['Class', 'Support', 'AUC', 'Avg Prec', 'Accuracy', 'Sens (Recall)', 'Spec', 'PPV (Prec)',
                               'NPV', 'Dice (F1)'])
    df.set_index('Class', inplace=True)

    # Thêm dòng Macro Average
    macro_avg = df.mean()
    macro_avg['Support'] = df['Support'].sum()  # Support là tổng
    df.loc['Macro Avg'] = macro_avg

    # In Format
    pd.options.display.float_format = '{:.3f}'.format
    print(df.to_string())

    print("\n" + "=" * 80)
    print("⬛ CONFUSION MATRIX (TEST SET)")
    print("=" * 80)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(9))
    cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    print(cm_df.to_string())


# ==========================================
# HÀM INFERENCE CHO TEST SET (XỬ LÝ UNK)
# ==========================================
def inference_test_with_unk(test_loader, model, threshold, device):
    print("\n🚀 Bắt đầu Inference trên tập Test...")
    model.eval()

    all_preds = []
    all_trues = []
    all_probs = []  # Phục vụ tính AUC cho 9 lớp

    with torch.no_grad():
        for images, labels_str, _ in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)  # probs có shape [Batch, 8]

            max_probs, preds = torch.max(probs, dim=1)

            for i in range(len(preds)):
                true_idx = CLASS_MAP[labels_str[i]]
                all_trues.append(true_idx)

                prob_vector = probs[i].cpu().numpy().tolist()

                # --- LOGIC PHÁT HIỆN UNK ---
                if max_probs[i].item() < threshold:
                    # Gán nhãn là UNK (Index 8)
                    final_pred = 8
                    # Tính xác suất bị "Đẩy ra ngoài" (Outlier prob) để dùng cho AUC của UNK
                    unk_prob = 1.0 - max_probs[i].item()
                else:
                    final_pred = preds[i].item()
                    unk_prob = 0.0

                all_preds.append(final_pred)

                # Append thêm xác suất của lớp UNK vào vector để có đủ 9 chiều
                prob_vector.append(unk_prob)

                # Chuẩn hóa lại tổng xác suất 9 lớp = 1.0
                prob_vector = np.array(prob_vector)
                prob_vector = prob_vector / np.sum(prob_vector)
                all_probs.append(prob_vector)

    return np.array(all_trues), np.array(all_preds), np.array(all_probs)


# ==========================================
# MAIN RUNNER (CHẠY THỬ TRÊN SAMPLE)
# ==========================================
def run_experiment_sample():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Đang sử dụng thiết bị: {device}")

    # 1. Khởi tạo Dataset & DataLoader
    # LƯU Ý: Đổi đường dẫn trỏ tới sample_dataset của bạn
    BASE_SAMPLE_DIR = r"E:\pre-thesis\data\2019\sample_dataset"

    df_val = pd.read_csv(os.path.join(BASE_SAMPLE_DIR, "val", "val.csv"))
    val_dataset = ISICDataset(df_val, os.path.join(BASE_SAMPLE_DIR, "val"), split='val')
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

    df_test = pd.read_csv(os.path.join(BASE_SAMPLE_DIR, "test", "test.csv"))
    test_dataset = ISICDataset(df_test, os.path.join(BASE_SAMPLE_DIR, "test"), split='test')
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

    # 2. Khởi tạo Model (Baseline 1)
    model = Baseline1_Standard(num_classes=8).to(device)

    # Giả lập: Nếu bạn chưa có file weights, model sẽ dùng Random Weights để chạy test code
    weight_path = 'exp1_best_weights.pth'
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location=device))
        print("✅ Đã load pre-trained weights.")
    else:
        print("⚠️ Chưa có file weights, đang chạy bằng Random Weights để kiểm tra pipeline.")

    # 3. Tính Threshold từ Validation
    unk_threshold = compute_unk_threshold_softmax(val_loader, model, device)

    # 4. Chạy Inference trên Test và Phân loại UNK
    y_true, y_pred, y_probs = inference_test_with_unk(test_loader, model, unk_threshold, device)

    # 5. In bảng kết quả
    print_evaluation_table(y_true, y_pred, y_probs)


if __name__ == "__main__":
    run_experiment_sample()