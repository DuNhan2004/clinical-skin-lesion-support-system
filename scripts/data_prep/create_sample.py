import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import pandas as pd
import shutil
from pathlib import Path

# --- CẤU HÌNH ĐƯỜNG DẪN ---
BASE_DIR = Path(r"E:\pre-thesis\data\2019\dataset_22798_2533_8238_UNK_cropped")
SAMPLE_DIR = BASE_DIR.parent / "sample_dataset"
META_PATH = Path(r"C:\Users\DuNhan\Downloads\ISIC_2019_Training_Metadata.csv")  # Thêm đường dẫn metadata


def create_sample_dataset():
    print(f"\n⏳ Đang tạo sample dataset tại {SAMPLE_DIR}...")
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # Đọc và tiền xử lý metadata gốc (xóa _downsampled)
    print("⏳ Đang chuẩn bị dữ liệu metadata gốc...")
    df_meta_master = pd.read_csv(META_PATH)
    df_meta_master['image'] = df_meta_master['image'].str.replace('_downsampled', '', regex=False)

    # Định nghĩa các class cho từng tập
    classes_8 = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
    classes_9 = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']

    # Cấu hình số lượng lấy mẫu cho từng tập
    configs = {
        'train': {'classes': classes_8, 'n_per_class': 10},  # 8 class * 10 = 80 ảnh
        'val': {'classes': classes_8, 'n_per_class': 2},  # 8 class * 2 = 16 ảnh
        'test': {'classes': classes_9, 'n_per_class': 2}  # 9 class * 2 = 18 ảnh
    }

    for split, config in configs.items():
        split_in_dir = BASE_DIR / split
        split_out_dir = SAMPLE_DIR / split
        split_out_dir.mkdir(parents=True, exist_ok=True)

        csv_path = split_in_dir / f"{split}.csv"
        if not csv_path.exists():
            print(f"⚠️ Không tìm thấy {csv_path}. Bỏ qua tập {split}.")
            continue

        df = pd.read_csv(csv_path)
        img_col = 'image' if 'image' in df.columns else df.columns[0]

        sampled_dfs = []

        # Lấy mẫu dựa trên từng cột One-Hot
        for cls in config['classes']:
            if cls in df.columns:
                # Lọc các dòng thuộc class hiện tại
                df_cls = df[df[cls] == 1.0]
                if not df_cls.empty:
                    n_samples = min(len(df_cls), config['n_per_class'])
                    sampled_dfs.append(df_cls.sample(n=n_samples, random_state=42))

        # Gộp dữ liệu đã lấy mẫu lại
        if sampled_dfs:
            sampled_df = pd.concat(sampled_dfs).reset_index(drop=True)
            # Shuffle (xáo trộn)
            sampled_df = sampled_df.sample(frac=1, random_state=42).reset_index(drop=True)

            # Copy file ảnh và đếm số lượng thành công
            count_copied = 0
            for img_name in sampled_df[img_col]:
                src = split_in_dir / f"{img_name}.jpg"  # Đã sửa thành .jpg
                dst = split_out_dir / f"{img_name}.jpg"
                if src.exists():
                    shutil.copy2(src, dst)
                    count_copied += 1

            # Lưu file CSV One-Hot
            sampled_df.to_csv(split_out_dir / f"{split}.csv", index=False)

            # --- TẠO VÀ LƯU METADATA CHO SAMPLE ---
            # Dùng how='left' để đảm bảo không bị rớt dòng nào, kể cả khi tập test không có metadata
            df_sample_meta = pd.merge(sampled_df[[img_col]], df_meta_master, left_on=img_col, right_on='image',
                                      how='left')

            # Loại bỏ cột lesion_id nếu có
            if 'lesion_id' in df_sample_meta.columns:
                df_sample_meta = df_sample_meta.drop(columns=['lesion_id'])

            out_meta_path = split_out_dir / f"{split}_metadata.csv"
            df_sample_meta.to_csv(out_meta_path, index=False)

            print(
                f"✅ Sample {split}: Đã copy {count_copied} ảnh, tạo {split}.csv và {split}_metadata.csv ({len(sampled_df)} dòng).")
        else:
            print(f"⚠️ Tập {split} không có dữ liệu để lấy mẫu.")


if __name__ == "__main__":
    create_sample_dataset()