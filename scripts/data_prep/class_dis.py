import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def count_classes(csv_path):
    print(f"Loading CSV: {csv_path}...")

    # 1. Đọc file CSV (Read the CSV file)
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[!] Error: Không tìm thấy file (File not found at) {csv_path}")
        return

    # 2. Lấy danh sách các cột nhãn, bỏ qua cột 'image'
    # (Get label columns, skip the 'image' column)
    classes = df.columns[1:]

    # 3. Đếm số lượng ảnh bằng cách tính tổng (Sum the columns)
    # df[classes].sum() cộng tất cả các giá trị 1.0 lại với nhau
    # .sort_values(ascending=False) sắp xếp từ cao xuống thấp
    class_counts = df[classes].sum().sort_values(ascending=False)

    # 4. In kết quả dạng văn bản (Print textual results)
    print("\n" + "="*45)
    print(" SỐ LƯỢNG ẢNH TỪNG CLASS (IMAGE COUNT PER CLASS)")
    print("="*45)

    for cls, count in class_counts.items():
        # Định dạng in cho đẹp mắt (Formatted printing)
        print(f"Class {cls:<5}: {int(count):>7} images")

    print("-" * 45)
    print(f"Total unique records (Tổng số bản ghi): {len(df)}")
    print("="*45)

    # 5. Vẽ biểu đồ trực quan (Plot a visual bar chart)
    plt.figure(figsize=(12, 6))

    # Sử dụng seaborn để vẽ (Draw using seaborn)
    # Nếu báo lỗi palette, hãy thêm tham số hue=class_counts.index
    ax = sns.barplot(
        x=class_counts.index,
        y=class_counts.values,
        hue=class_counts.index,
        palette="viridis",
        legend=False
    )

    # Thêm số lượng chính xác lên đầu mỗi cột cột (Add numbers on top of bars)
    for p in ax.patches:
        height = p.get_height()
        if height > 0: # Chỉ in số nếu cột lớn hơn 0
            ax.annotate(f'{int(height)}',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom',
                        fontsize=10, color='black', xytext=(0, 5),
                        textcoords='offset points')

    # Trang trí biểu đồ (Decorate the chart)
    plt.title("Class Distribution in Training Set", fontsize=16, fontweight='bold')
    plt.xlabel("Disease Classes", fontsize=12)
    plt.ylabel("Number of Images", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    # Lưu và hiển thị (Save and show)
    plt.savefig("class_distribution.png", dpi=300, bbox_inches='tight')
    print("\n[graph] Saved plot to file: 'class_distribution.png'.")
    plt.show()

# --- EXECUTION ---
if __name__ == "__main__":
    # Đổi đường dẫn này theo hệ thống của bạn (Update this path)
    CSV_FILE = "/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_22798_2533_8238_UNK_cropped/train/train.csv"

    count_classes(CSV_FILE)