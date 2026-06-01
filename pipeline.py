import os
import cv2
import numpy as np
import pandas as pd
import torch
import random
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import Config

# --------------------------
# 2. HÀM TIỀN XỬ LÝ CỐT LÕI (DÙNG CHUNG)
# --------------------------
def process_and_smart_resize(img_np, target_size=384, threshold=20, erosion_iters=9, blur_kernel=31,
                             corner_size_ratio=0.05, corner_black_thresh=0.6):
    """
    Kiểm tra viền đen (scope) bằng cách quét 4 góc ảnh.
    Tránh việc nhận diện nhầm khối u đen ở giữa ảnh thành viền scope.
    """
    h_orig, w_orig = img_np.shape[:2]
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 1. Tạo mask thô để tách nền đen và vùng da
    _, rough_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # 2. KIỂM TRA 4 GÓC (CORNER CHECK)
    # Kích thước vùng kiểm tra ở mỗi góc (ví dụ: 5% kích thước ảnh)
    ch = max(1, int(h_orig * corner_size_ratio))
    cw = max(1, int(w_orig * corner_size_ratio))

    # Cắt 4 góc từ rough_mask
    corners = [
        rough_mask[0:ch, 0:cw],  # Góc trên-trái (Top-Left)
        rough_mask[0:ch, w_orig - cw:w_orig],  # Góc trên-phải (Top-Right)
        rough_mask[h_orig - ch:h_orig, 0:cw],  # Góc dưới-trái (Bottom-Left)
        rough_mask[h_orig - ch:h_orig, w_orig - cw:w_orig]  # Góc dưới-phải (Bottom-Right)
    ]

    black_corners_count = 0
    for corner in corners:
        # Giá trị 0 trong rough_mask tương đương với pixel đen
        black_pixels = np.sum(corner == 0)
        total_pixels = ch * cw

        # Nếu góc này chứa nhiều hơn corner_black_thresh (vd: 60%) là màu đen
        if (black_pixels / total_pixels) > corner_black_thresh:
            black_corners_count += 1

    # Nếu có ít nhất 3 góc bị đen, ta khẳng định đây là viền scope
    has_scope = black_corners_count >= 3

    # ==========================================
    # TRƯỜNG HỢP 1: KHÔNG CÓ VIỀN ĐEN (NO SCOPE)
    # ==========================================
    if not has_scope:
        # Tính mean color của toàn bộ ảnh
        mean_val = img_np.mean(axis=(0, 1)).astype(np.uint8)

        # Tìm cạnh lớn nhất để tạo canvas vuông
        max_dim = max(h_orig, w_orig)
        square_canvas = np.full((max_dim, max_dim, 3), mean_val, dtype=np.uint8)

        # Căn giữa ảnh gốc vào canvas vuông
        y_offset = (max_dim - h_orig) // 2
        x_offset = (max_dim - w_orig) // 2
        square_canvas[y_offset:y_offset + h_orig, x_offset:x_offset + w_orig] = img_np

        # Resize mượt mà
        if max_dim > target_size:
            final_img = cv2.resize(square_canvas, (target_size, target_size), interpolation=cv2.INTER_AREA)
        else:
            final_img = cv2.resize(square_canvas, (target_size, target_size), interpolation=cv2.INTER_CUBIC)

        return final_img

    # ==========================================
    # TRƯỜNG HỢP 2: CÓ VIỀN ĐEN (HAS SCOPE)
    # ==========================================
    contours, _ = cv2.findContours(rough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_mask = np.zeros_like(rough_mask)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(solid_mask, [largest_contour], 0, 255, -1)
        x, y, w, h = cv2.boundingRect(largest_contour)

        img_cropped = img_np[y:y + h, x:x + w]
        mask_cropped = solid_mask[y:y + h, x:x + w]
    else:
        img_cropped = img_np.copy()
        mask_cropped = solid_mask.copy()

    kernel = np.ones((5, 5), np.uint8)
    eroded_mask = cv2.erode(mask_cropped, kernel, iterations=erosion_iters)

    skin_pixels = img_cropped[eroded_mask == 255]
    if len(skin_pixels) > 0:
        mean_val = skin_pixels.mean(axis=0)
    else:
        mean_val = np.array([0, 0, 0])

    mean_canvas = np.full(img_cropped.shape, mean_val, dtype=np.uint8)
    blur_kernel = blur_kernel if blur_kernel % 2 != 0 else blur_kernel + 1

    alpha = cv2.GaussianBlur(eroded_mask, (blur_kernel, blur_kernel), 0)
    alpha_3d = np.expand_dims(alpha.astype(float) / 255.0, axis=-1)

    blended_cropped = (img_cropped.astype(float) * alpha_3d) + (mean_canvas.astype(float) * (1.0 - alpha_3d))
    blended_cropped = blended_cropped.astype(np.uint8)

    h_c, w_c = blended_cropped.shape[:2]
    max_dim = max(h_c, w_c)

    square_canvas = np.full((max_dim, max_dim, 3), mean_val, dtype=np.uint8)
    y_offset = (max_dim - h_c) // 2
    x_offset = (max_dim - w_c) // 2
    square_canvas[y_offset:y_offset + h_c, x_offset:x_offset + w_c] = blended_cropped

    if max_dim > target_size:
        final_img = cv2.resize(square_canvas, (target_size, target_size), interpolation=cv2.INTER_AREA)
    else:
        final_img = cv2.resize(square_canvas, (target_size, target_size), interpolation=cv2.INTER_CUBIC)

    return final_img

# --------------------------
# 3. TRANSFORMS CHO PYTORCH
# --------------------------
def get_transforms():
    """Chỉ thực hiện chuẩn hóa vì ảnh đã được xử lý và augment sẵn trên ổ cứng"""
    return A.Compose([
        A.Resize(Config.IMG_SIZE, Config.IMG_SIZE),
        A.Normalize(mean=Config.MEAN, std=Config.STD),
        ToTensorV2()
    ])


# --------------------------
# 4. DATASET CLASS
# --------------------------
class ISICDataset(Dataset):
    def __init__(self, df, img_dir, split='train'):
        self.img_dir = img_dir
        self.split = split
        self.img_col = 'image' if 'image' in df.columns else df.columns[0]
        self.class_cols = [col for col in df.columns if col != self.img_col]

        # Load thẳng CSV, không cần undersample ở đây nữa vì đã làm lúc tạo Offline Dataset
        self.df = df.reset_index(drop=True)
        self.transform = get_transforms()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = f"{row[self.img_col]}.jpg"
        img_path = os.path.join(self.img_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Không thể đọc ảnh: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        class_values = row[self.class_cols]
        label_str = class_values.idxmax()

        augmented = self.transform(image=image)
        image_tensor = augmented['image']

        # Trả về img_path (chuỗi) thay vì ảnh gốc (numpy) để tránh lỗi DataLoader Collate
        return image_tensor, label_str, img_path

# --------------------------
# 5. DATA LOADER HELPERS
# --------------------------
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_standard_dataloaders(base_data_dir=Config.BASE_DATA_DIR, batch_size=Config.BATCH_SIZE, num_workers=Config.NUM_WORKERS):
    """Tạo DataLoader chuẩn cho Train và Validation (dùng cho Baseline 1 & 2)"""
    g = torch.Generator()
    g.manual_seed(42)

    # Load Train
    df_train = pd.read_csv(os.path.join(base_data_dir, "train", "train.csv"))
    train_dataset = ISICDataset(df_train, os.path.join(base_data_dir, "train"), split='train')
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=True,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g
    )
    # Load Val
    df_val = pd.read_csv(os.path.join(base_data_dir, "val", "val.csv"))
    val_dataset = ISICDataset(df_val, os.path.join(base_data_dir, "val"), split='val')
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g
    )
    
    return train_loader, val_loader

def get_test_dataloader(base_data_dir=Config.BASE_DATA_DIR, batch_size=Config.BATCH_SIZE, num_workers=Config.NUM_WORKERS):
    """Tạo DataLoader chuẩn cho Test (dùng cho Baseline 1 & 2)"""
    g = torch.Generator()
    g.manual_seed(42)

    df_test = pd.read_csv(os.path.join(base_data_dir, "test", "test.csv"))
    test_dataset = ISICDataset(df_test, os.path.join(base_data_dir, "test"), split='test')
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g
    )
    return test_loader