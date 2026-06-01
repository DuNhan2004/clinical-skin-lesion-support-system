import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import pandas as pd
from pathlib import Path

# --- CẤU HÌNH ĐƯỜNG DẪN ---
BASE_DIR = Path(r"E:\pre-thesis\data\2019\dataset_22798_2533_8238_UNK_cropped")
META_PATH = Path(r"C:\Users\DuNhan\Downloads\ISIC_2019_Training_Metadata.csv")

def split_metadata():
    print("⏳ Đang đọc và tiền xử lý file metadata...")
    df_meta = pd.read_csv(META_PATH)

    # Xóa hậu tố '_downsampled' trong cột 'image' để đồng bộ key khi merge
    df_meta['image'] = df_meta['image'].str.replace('_downsampled', '', regex=False)

    for split in ['train', 'val']:
        split_csv_path = BASE_DIR / split / f"{split}.csv"
        out_path = BASE_DIR / split / f"{split}_metadata.csv"

        if not split_csv_path.exists():
            print(f"⚠️ Không tìm thấy {split_csv_path}")
            continue

        # Xóa file metadata cũ nếu đã tồn tại để tránh rác/trùng lặp
        if out_path.exists():
            try:
                os.remove(out_path)
                print(f"🗑️ Đã dọn dẹp file cũ: {out_path.name}")
            except Exception as e:
                print(f"❌ Lỗi khi xóa file {out_path.name}: {e}")

        df_split = pd.read_csv(split_csv_path)
        img_col = 'image' if 'image' in df_split.columns else df_split.columns[0]

        # Merge để lấy metadata (dùng inner join vì lúc này chuỗi đã khớp hoàn toàn)
        df_split_meta = pd.merge(df_split[[img_col]], df_meta, left_on=img_col, right_on='image', how='inner')

        # Loại bỏ cột lesion_id nếu có
        if 'lesion_id' in df_split_meta.columns:
            df_split_meta = df_split_meta.drop(columns=['lesion_id'])

        # Lưu file mới
        df_split_meta.to_csv(out_path, index=False)
        print(f"✅ Đã tạo file mới: {out_path} ({len(df_split_meta)} dòng - Đã loại bỏ lesion_id)")

if __name__ == "__main__":
    split_metadata()