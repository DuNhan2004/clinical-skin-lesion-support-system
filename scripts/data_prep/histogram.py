import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm


def analyze_average_histogram():
    # Sử dụng tập sample_dataset để chạy nhanh
    img_dir = Path(r"E:\pre-thesis\data\2019\sample_dataset\train")
    csv_path = img_dir / "train.csv"

    if not csv_path.exists():
        print(f"❌ Không tìm thấy file {csv_path}")
        return

    df = pd.read_csv(csv_path)
    img_col = 'image' if 'image' in df.columns else df.columns[0]

    # Khởi tạo mảng chứa tổng giá trị histogram (256 mức sáng)
    hist_sum = np.zeros((256, 1))
    valid_images = 0

    print("⏳ Đang tính toán Histogram trung bình...")
    for img_name in tqdm(df[img_col]):
        img_path = img_dir / f"{img_name}.jpg"
        if not img_path.exists():
            continue

        # Đọc ảnh dưới dạng Grayscale
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None: continue

        # Tính histogram cho ảnh hiện tại
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_sum += hist
        valid_images += 1

    if valid_images == 0:
        print("❌ Không đọc được ảnh nào.")
        return

    # Tính trung bình và vẽ biểu đồ
    hist_avg = hist_sum / valid_images

    plt.figure(figsize=(12, 6))  # Mở rộng chiều ngang một chút
    plt.plot(hist_avg, color='black', linewidth=2)
    plt.title("Biểu đồ Tần suất Điểm ảnh Trung bình (Average Grayscale Histogram)", fontsize=14, fontweight='bold')
    plt.xlabel("Mức xám (Grayscale Value: 0 -> 255)", fontsize=12)
    plt.ylabel("Số lượng điểm ảnh trung bình", fontsize=12)

    plt.axvspan(0, 5, color='red', alpha=0.2, label='Đỉnh viền đen (Nhiễu)')
    plt.axvspan(10, 30, color='green', alpha=0.2, label='Vùng Thung lũng (Ngưỡng cắt lý tưởng)')

    plt.ylim(0, np.percentile(hist_avg[10:], 99) * 1.5)
    plt.xlim(0, 255)

    # --- ĐIỂM CẬP NHẬT TRỤC X ---
    # Chia vạch mỗi 10 đơn vị và xoay 45 độ cho dễ đọc
    plt.xticks(np.arange(0, 256, 10), rotation=45)

    plt.grid(axis='both', linestyle='--', alpha=0.5)  # Bật luôn lưới dọc để gióng mốc dễ hơn
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    analyze_average_histogram()