import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm


def calculate_kept_area_ratio(gray_img, threshold):
    """Tính tỷ lệ diện tích khung cắt so với ảnh gốc bằng thuật toán 'Từ ngoài vào trong'"""
    _, mask = cv2.threshold(gray_img, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return 1.0  # Nếu không tìm thấy gì, coi như giữ nguyên ảnh (100%)

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    original_area = gray_img.shape[0] * gray_img.shape[1]
    cropped_area = w * h
    return cropped_area / original_area


def grid_search_thresholds():
    img_dir = Path(r"E:\pre-thesis\data\2019\sample_dataset\train")
    csv_path = img_dir / "train.csv"

    if not csv_path.exists(): return
    df = pd.read_csv(csv_path)
    img_col = 'image' if 'image' in df.columns else df.columns[0]

    # Dải Threshold cần thử nghiệm
    thresholds_to_test = [0, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
    results = {th: [] for th in thresholds_to_test}

    print("⏳ Đang chạy Grid Search qua các mức Threshold...")
    for img_name in tqdm(df[img_col]):
        img_path = img_dir / f"{img_name}.jpg"
        if not img_path.exists(): continue

        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None: continue

        # Test từng mức threshold trên cùng 1 ảnh
        for th in thresholds_to_test:
            ratio = calculate_kept_area_ratio(gray, th)
            results[th].append(ratio)

    # Tính trung bình tỷ lệ diện tích cho mỗi Threshold
    avg_ratios = [np.mean(results[th]) * 100 for th in thresholds_to_test]  # Đổi sang phần trăm %

    # Vẽ biểu đồ Line Chart
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds_to_test, avg_ratios, marker='o', linestyle='-', color='b', linewidth=2)

    plt.title("Ảnh hưởng của Threshold đến Kích thước Vùng da Giữ lại", fontsize=14)
    plt.xlabel("Giá trị Threshold", fontsize=12)
    plt.ylabel("Tỷ lệ Diện tích Bounding Box Trung bình (%)", fontsize=12)

    # Ghi chú lên các điểm
    for i, txt in enumerate(avg_ratios):
        plt.annotate(f"{txt:.1f}%", (thresholds_to_test[i], avg_ratios[i]),
                     textcoords="offset points", xytext=(0, 10), ha='center')

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(thresholds_to_test)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    grid_search_thresholds()