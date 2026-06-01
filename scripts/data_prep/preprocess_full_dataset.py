import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import cv2
import pandas as pd
import shutil
from pathlib import Path
from tqdm import tqdm
import albumentations as A

# Gọi trực tiếp hàm cốt lõi từ pipeline.py
from pipeline import process_and_smart_resize, Config

# ==========================================
# CẤU HÌNH OFFLINE PIPELINE
# ==========================================
MINORITY_CLASSES = ['DF', 'VASC', 'SCC', 'AK', 'UNK']
AUG_COUNT = 5  # Số ảnh sinh thêm cho mỗi ảnh lớp thiểu số
NV_KEEP_RATIO = 0.60  # Tỷ lệ giữ lại lớp NV

# Thư mục NGUỒN và THƯ MỤC LÀM VIỆC TẠM THỜI
INPUT_BASE = r"E:\pre-thesis\data\2019\dataset_25165_2547_8238_UNK_cropped"
FINAL_DIR_PATH = r"E:\pre-thesis\data\2019"
TEMP_OUTPUT_BASE = os.path.join(FINAL_DIR_PATH, "dataset_processing_temp")

# Kịch bản Augmentation
AUG_PIPELINE = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05), rotate=[-20, 20], p=1.0)
])


def create_offline_dataset():
    # Khởi tạo bộ đếm tự động
    split_counts = {'train': 0, 'val': 0, 'test': 0}

    for split in ["train", "val", "test"]:
        in_dir = Path(INPUT_BASE) / split
        out_dir = Path(TEMP_OUTPUT_BASE) / split
        out_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(in_dir / f"{split}.csv")
        df_meta = pd.read_csv(in_dir / f"{split}_metadata.csv") if (in_dir / f"{split}_metadata.csv").exists() else None

        new_rows = []
        new_meta_rows = []

        # 1. CÂN BẰNG DỮ LIỆU (Chỉ áp dụng cho Train)
        if split == "train" and 'NV' in df.columns:
            df_nv = df[df['NV'] == 1.0]
            df_others = df[df['NV'] == 0.0]

            nv_keep_count = int(len(df_nv) * NV_KEEP_RATIO)
            df_nv_sampled = df_nv.sample(n=nv_keep_count, random_state=42)
            df_to_process = pd.concat([df_others, df_nv_sampled])
            print(f"📉 Đã cắt giảm lớp NV tập Train xuống {NV_KEEP_RATIO * 100}% ({nv_keep_count} ảnh)")
        else:
            df_to_process = df

        print(f"\n🚀 Đang xử lý tập: {split.upper()}")
        for _, row in tqdm(df_to_process.iterrows(), total=len(df_to_process)):
            img_id = row['image']
            img_path = in_dir / f"{img_id}.jpg"

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None: continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # --- 2. XỬ LÝ VIỀN CHO ẢNH GỐC ---
            processed_orig = process_and_smart_resize(img_rgb, target_size=Config.IMG_SIZE)
            cv2.imwrite(str(out_dir / f"{img_id}.jpg"), cv2.cvtColor(processed_orig, cv2.COLOR_RGB2BGR))

            new_rows.append(row.to_dict())
            if df_meta is not None:
                new_meta_rows.append(df_meta[df_meta['image'] == img_id].iloc[0].to_dict())

            # --- 3. AUGMENTATION CHO LỚP THIỂU SỐ (Chỉ tập Train) ---
            if split == "train":
                label = row[[col for col in df.columns if col != 'image']].idxmax()

                if label in MINORITY_CLASSES:
                    for i in range(1, AUG_COUNT + 1):
                        aug_id = f"{img_id}_aug_{i}"

                        augmented = AUG_PIPELINE(image=img_rgb)['image']
                        processed_aug = process_and_smart_resize(augmented, target_size=Config.IMG_SIZE)

                        cv2.imwrite(str(out_dir / f"{aug_id}.jpg"), cv2.cvtColor(processed_aug, cv2.COLOR_RGB2BGR))

                        aug_row = row.to_dict()
                        aug_row['image'] = aug_id
                        new_rows.append(aug_row)

                        if df_meta is not None:
                            aug_meta_row = df_meta[df_meta['image'] == img_id].iloc[0].to_dict()
                            aug_meta_row['image'] = aug_id
                            new_meta_rows.append(aug_meta_row)

        # 4. LƯU LẠI FILE CSV MỚI
        pd.DataFrame(new_rows).to_csv(out_dir / f"{split}.csv", index=False)
        if df_meta is not None:
            pd.DataFrame(new_meta_rows).to_csv(out_dir / f"{split}_metadata.csv", index=False)

        # 5. GHI NHẬN SỐ LƯỢNG ẢNH CỦA TẬP HIỆN TẠI
        split_counts[split] = len(new_rows)

    # ==========================================
    # BƯỚC CUỐI: ĐỔI TÊN THƯ MỤC THEO SỐ LƯỢNG THỰC TẾ
    # ==========================================
    final_folder_name = f"dataset_{split_counts['train']}_{split_counts['val']}_{split_counts['test']}_UNK_cropped"
    final_output_path = os.path.join(FINAL_DIR_PATH, final_folder_name)

    # Nếu thư mục đích đã tồn tại từ những lần chạy trước, xóa nó để tránh xung đột
    if os.path.exists(final_output_path):
        shutil.rmtree(final_output_path)

    # Đổi tên từ 'dataset_processing_temp' sang tên chính thức
    os.rename(TEMP_OUTPUT_BASE, final_output_path)

    print(f"\n✅ Hoàn tất toàn bộ! Dữ liệu Offline đã được lưu tại:\n {final_output_path}")

if __name__ == "__main__":
    create_offline_dataset()