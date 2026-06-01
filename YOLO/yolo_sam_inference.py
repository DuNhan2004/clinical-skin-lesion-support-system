import cv2
import torch
import os
from ultralytics import YOLO
from pathlib import Path

# --- CẤU HÌNH (CONFIG) ---
# 1. Đường dẫn mô hình YOLO đã train (Best model)
YOLO_PATH = 'runs/detect/runs/isic_final/lesion_model_cpu/weights/best.pt'

# 2. Thư mục ảnh cần chạy thử (Test images)
IMAGE_DIR = 'yolo_dataset_fixed/test/images'
OUTPUT_DIR = 'runs/yolo_cropped_results'

# 3. Thiết bị (Device) - Chuyển sang dùng GPU
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Running on device: {DEVICE}")

def main():
    # 1. Tạo thư mục kết quả
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 2. Load YOLO
    print("⏳ Loading YOLOv8...")
    yolo_model = YOLO(YOLO_PATH)

    # 3. Lấy danh sách ảnh
    image_paths = list(Path(IMAGE_DIR).glob("*.jpg")) + list(Path(IMAGE_DIR).glob("*.png"))
    print(f"👉 Found {len(image_paths)} images.")

    # 4. Vòng lặp xử lý từng ảnh
    for img_path in image_paths:
        filename = img_path.name
        print(f"Processing: {filename}...")

        # Đọc ảnh
        image = cv2.imread(str(img_path))
        if image is None: continue

        # Chạy YOLO để lấy Box (sử dụng GPU)
        yolo_results = yolo_model(image, conf=0.4, verbose=False, device=DEVICE)

        # Nếu không tìm thấy vết thương nào thì bỏ qua (hoặc lưu nguyên bản tùy ý)
        if len(yolo_results[0].boxes) == 0:
            print(f"   ⚠️ No lesion detected by YOLO in {filename}")
            continue

        # Lấy box đầu tiên (có độ tin cậy cao nhất)
        box = yolo_results[0].boxes.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = map(int, box)

        # Trích xuất (Crop) vùng bounding box từ ảnh gốc
        cropped_image = image[y1:y2, x1:x2]

        # Lưu kết quả ảnh đã crop
        save_path = os.path.join(OUTPUT_DIR, f"cropped_{filename}")
        cv2.imwrite(save_path, cropped_image)
        print(f"   Saved to {save_path}")

    print("-" * 40)
    print(f"Hoàn tất! Kiểm tra thư mục: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()