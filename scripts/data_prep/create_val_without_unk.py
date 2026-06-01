import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import pandas as pd
import shutil
from tqdm import tqdm


def create_val_filtered():
    # ==========================================
    # 1. CẤU HÌNH ĐƯỜNG DẪN
    # ==========================================
    base_dir = r"E:\pre-thesis\data\2019\dataset_33545_2587_8238_UNK_cropped"
    source_dir = os.path.join(base_dir, "val")

    # Đổi tên thư mục đích để phản ánh việc lọc cả UNK và NV
    dest_dir = os.path.join(base_dir, "val_filtered_UNK_NV")

    os.makedirs(dest_dir, exist_ok=True)

    source_csv = os.path.join(source_dir, "val.csv")
    source_meta = os.path.join(source_dir, "val_metadata.csv")

    dest_csv = os.path.join(dest_dir, "val.csv")
    dest_meta = os.path.join(dest_dir, "val_metadata.csv")

    print(f"📂 Đang đọc dữ liệu từ: {source_dir}")

    # ==========================================
    # 2. XỬ LÝ FILE CSV
    # ==========================================
    df_val = pd.read_csv(source_csv)
    df_meta = pd.read_csv(source_meta)

    # BƯỚC 2.1: LỌC BỎ HOÀN TOÀN LỚP UNK
    df_val_no_unk = df_val[df_val['UNK'] == 0.0].copy()

    # BƯỚC 2.2: GIẢM 40% LỚP NV (Seed = 42)
    # Tách riêng tập chứa NV và tập không chứa NV
    df_nv = df_val_no_unk[df_val_no_unk['NV'] == 1.0]
    df_other_classes = df_val_no_unk[df_val_no_unk['NV'] == 0.0]

    nv_original_count = len(df_nv)

    # Giữ lại 60% dữ liệu lớp NV (tức là xóa 40%)
    df_nv_kept = df_nv.sample(frac=0.6, random_state=42)
    nv_kept_count = len(df_nv_kept)

    print(
        f"📉 Lớp NV: Ban đầu có {nv_original_count} ảnh -> Giữ lại {nv_kept_count} ảnh (Đã xóa {nv_original_count - nv_kept_count} ảnh).")

    # Gộp lại dữ liệu đã lọc (các lớp khác + lớp NV đã giảm)
    df_val_final = pd.concat([df_other_classes, df_nv_kept])

    # (Tùy chọn) Xáo trộn lại thứ tự các dòng để NV không bị dồn xuống cuối cùng
    df_val_final = df_val_final.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Lấy danh sách ID ảnh cuối cùng
    valid_image_ids = df_val_final['image'].tolist()

    # BƯỚC 2.3: ĐỒNG BỘ METADATA
    df_meta_final = df_meta[df_meta['image'].isin(valid_image_ids)].copy()

    # Lưu CSV
    df_val_final.to_csv(dest_csv, index=False)
    df_meta_final.to_csv(dest_meta, index=False)

    print(f"✅ Đã xử lý xong CSV. Tổng ảnh ban đầu: {len(df_val)} | Tổng ảnh cuối cùng: {len(df_val_final)}")

    # ==========================================
    # 3. COPY ẢNH SANG THƯ MỤC MỚI
    # ==========================================
    print(f"⏳ Đang copy {len(valid_image_ids)} ảnh sang thư mục {dest_dir}...")

    missing_images = []

    for img_id in tqdm(valid_image_ids, desc="Copying images"):
        img_name = f"{img_id}.jpg"
        src_img_path = os.path.join(source_dir, img_name)
        dst_img_path = os.path.join(dest_dir, img_name)

        if os.path.exists(src_img_path):
            shutil.copy2(src_img_path, dst_img_path)
        else:
            missing_images.append(img_name)

    if missing_images:
        print(f"\n⚠️ Cảnh báo: Không tìm thấy {len(missing_images)} ảnh trong thư mục gốc. Ví dụ: {missing_images[:5]}")
    else:
        print("\n🎉 Hoàn tất quá trình lọc dữ liệu!")


if __name__ == "__main__":
    create_val_filtered()