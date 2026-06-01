import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import argparse

# Thêm đường dẫn thư mục gốc của project để import từ config
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from config import Config

def main(csv_path):
    if not os.path.exists(csv_path):
        print(f"❌ Error: Không tìm thấy file '{csv_path}'")
        return

    print(f"📁 Đang đọc file: {csv_path}")
    df = pd.read_csv(csv_path)

    # Tìm các cột tương ứng với cấu hình Config.CLASS_NAMES
    class_cols = [col for col in Config.CLASS_NAMES if col in df.columns]
    
    if not class_cols:
        # Fallback trong trường hợp file CSV không có tên cột trùng với Config
        class_cols = [col for col in df.columns if col != 'image' and df[col].dtype in ['float64', 'int64']]
        if not class_cols:
            print("❌ Không tìm thấy các cột class chuẩn trong file CSV.")
            return

    # Tính tổng số lượng mẫu cho mỗi nhãn và sắp xếp giảm dần
    counts = df[class_cols].sum().sort_values(ascending=False)
    
    print("\n" + "="*45)
    print(f"📊 THỐNG KÊ SỐ LƯỢNG LỚP (Tổng cộng: {len(df)} mẫu)")
    print("="*45)
    
    for cls_name, count in counts.items():
        percent = (count / len(df)) * 100
        print(f"{cls_name:<8}: {int(count):>6} mẫu  ({percent:>5.2f}%)")

    # Vẽ biểu đồ Bar Chart
    plt.figure(figsize=(10, 6))
    bars = plt.bar(counts.index, counts.values, color='cornflowerblue', edgecolor='black', zorder=3)
    
    # Hiển thị con số trên đỉnh mỗi cột
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + (counts.max() * 0.01), 
                 int(yval), ha='center', va='bottom', fontweight='bold')

    plt.title(f"Class Distribution\n{os.path.basename(csv_path)}", fontsize=14, fontweight='bold')
    plt.xlabel("Classes", fontsize=12, fontweight='bold')
    plt.ylabel("Number of Images", fontsize=12, fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)
    
    # Lưu biểu đồ thành file ảnh PNG
    output_filename = f"eda_{os.path.splitext(os.path.basename(csv_path))[0]}.png"
    # Lưu tại thư mục gọi script hoặc cùng cấp với script
    out_path = os.path.join(os.getcwd(), output_filename)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\n🖼️ Đã lưu biểu đồ phân bố vào: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đếm số lượng mẫu trong từng class của file CSV.")
    
    # Cấu hình đường dẫn mặc định tới file CSV bạn đang mở
    # default_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/csv/derm12345_labels.csv'))
    default_path = os.path.abspath("/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK/train/train.csv")
    
    parser.add_argument("--csv", type=str, default=default_path, 
                        help="Đường dẫn đến file CSV cần phân tích")
    
    args = parser.parse_args()
    main(args.csv)
