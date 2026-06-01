import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score

from models import Proposed_VisionLanguage
from config import Config
from utils import get_logger, save_checkpoint, print_evaluation_table


# ==========================================
# DATASET DÀNH RIÊNG CHO TRAIN VISION-LANGUAGE (KÈM CAPTION)
# ==========================================
class ISIC_VL_Dataset(Dataset):
    def __init__(self, df_merged, img_dir, transform=None):
        self.df = df_merged
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['image'] + ".jpg"
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        caption = row['caption']
        return image, caption


# ==========================================
# DATASET DÀNH RIÊNG CHO VAL/TEST (KÈM METADATA)
# ==========================================
class ISIC_Eval_Dataset(Dataset):
    def __init__(self, df_merged, img_dir, transform=None):
        self.df = df_merged
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['image'] + ".jpg"
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # 1. Tuổi (Age): Là số, ép về float. PyTorch gom float (kể cả NaN) thành Tensor rất dễ dàng.
        age = row.get('age_approx', np.nan)
        age = float(age)

        # 2. Giới tính & Vị trí (Sex & Site): Là chữ. Dùng chuỗi rỗng "" nếu thiếu dữ liệu.
        sex = row.get('sex')
        sex = str(sex) if pd.notna(sex) else ""

        site = row.get('anatom_site_general')
        site = str(site) if pd.notna(site) else ""

        # 3. Nhãn (Label): Là chữ. Dùng 'UNK' nếu thiếu dữ liệu.
        label = "UNK"  # Giá trị mặc định an toàn
        for c in Config.CLASS_NAMES:
            # Quét qua các cột 'MEL', 'NV', 'BCC'...
            # Nếu cột nào có giá trị 1.0 (hoặc số 1), gán tên cột đó làm nhãn thực tế
            if row.get(c, 0.0) in [1.0, 1]:
                label = c
                break

        return image, age, sex, site, label


def generate_prompts(age, sex, site):
    age_str = f"{int(age)} tuổi" if pd.notna(age) else "không rõ độ tuổi"
    sex_str = "Nam" if sex == "male" else ("Nữ" if sex == "female" else "không rõ giới tính")
    site_str = site if pd.notna(site) else "không rõ vị trí"

    prompts = [
        f"Một hình ảnh tổn thương {c} trên bệnh nhân {sex_str}, {age_str}, vùng {site_str}."
        for c in Config.CLASS_NAMES
    ]
    return prompts


# ==========================================
# TRAINING LOOP CHÍNH
# ==========================================
def train_exp3():
    logger = get_logger("EXP3_Contrastive_VL")
    base_data_dir = Config.BASE_DATA_DIR

    # 1. Load Train Data
    df_train_main = pd.read_csv(os.path.join(base_data_dir, "train", "train.csv"))
    df_train_cap = pd.read_csv(os.path.join(base_data_dir, "train", "train_captions.csv"))
    df_train = pd.merge(df_train_main, df_train_cap, on="image")

    transform_train = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = ISIC_VL_Dataset(df_train, os.path.join(base_data_dir, "train"), transform=transform_train)
    train_loader = DataLoader(train_dataset, batch_size=Config.EXP3_BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True)

    # 2. Load Validation Data (Dùng cho Zero-shot Inference)
    df_val_main = pd.read_csv(os.path.join(base_data_dir, "val", "val.csv"))
    df_val_meta = pd.read_csv(os.path.join(base_data_dir, "val", "val_metadata.csv"))
    df_val = pd.merge(df_val_main, df_val_meta, on="image")

    transform_eval = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_dataset = ISIC_Eval_Dataset(df_val, os.path.join(base_data_dir, "val"), transform=transform_eval)
    val_loader = DataLoader(val_dataset, batch_size=Config.EXP3_VAL_BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    # 3. Khởi tạo Model
    model = Proposed_VisionLanguage(embed_dim=512, queue_size=512).to(Config.DEVICE)

    # =========================================================================
    # CHUYỂN GIAO HỌC TẬP (TRANSFER LEARNING) TỪ EXP 2 VÀO EXP 3
    # =========================================================================
    exp2_weight_path = os.path.join(Config.CHECKPOINT_DIR, "EXP2_Metric_Margin_0.3_best.pth")

    if os.path.exists(exp2_weight_path):
        logger.info(f"🔄 Đang nạp trọng số (Transfer Learning) từ EXP 2...")

        # Tải file weights (dùng weights_only=False nếu gặp lỗi bảo mật bản cũ)
        checkpoint = torch.load(exp2_weight_path, map_location=Config.DEVICE, weights_only=True)

        # Lấy từ điển trọng số của EXP2
        state_dict = checkpoint['model_state_dict']

        # Load vào mô hình EXP3. strict=False đảm bảo các layer của PubMedBERT và Queue
        # không có trong EXP2 sẽ bị bỏ qua và không gây ra lỗi Crash.
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

        logger.info(f"✅ Đã nạp thành công bộ trích xuất đặc trưng ảnh ConvNeXt từ EXP 2!")
    else:
        logger.warning(f"⚠️ Không tìm thấy file {exp2_weight_path}. Khởi tạo ConvNeXt bằng ImageNet mặc định.")
    # =========================================================================

    # 4. Khởi tạo Optimizer (Khai báo sau khi Model đã nhận trọng số mới)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.EXP3_WEIGHT_DECAY)

    logger.info("🚀 Bắt đầu huấn luyện EXP3: Contrastive Vision-Language (AMP fp16 & Memory Bank)")

    best_bal_acc = 0.0  # Đổi tiêu chí theo dõi thành Balanced Accuracy
    num_epochs = Config.EXP3_EPOCHS
    scaler = GradScaler()

    for epoch in range(num_epochs):
        # ------------------- TRAIN PHASE -------------------
        model.train()
        total_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [TRAIN]")
        for images, captions in loop:
            images = images.to(Config.DEVICE)
            optimizer.zero_grad()

            with autocast(device_type=Config.DEVICE.type):
                logits_per_image, logits_per_text = model(images, captions, Config.DEVICE)
                labels = torch.arange(len(images), dtype=torch.long, device=Config.DEVICE)
                loss_img = F.cross_entropy(logits_per_image, labels)
                loss_txt = F.cross_entropy(logits_per_text, labels)
                loss = (loss_img + loss_txt) / 2

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        logger.info(f"Epoch {epoch + 1} - Avg Train Loss: {avg_loss:.4f}")

        # ------------------- VALIDATION PHASE -------------------
        model.eval()
        all_preds = []
        all_trues = []
        all_probs = []

        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [VAL]")
            for images, ages, sexes, sites, labels in val_loop:
                images = images.to(Config.DEVICE)

                with autocast(device_type=Config.DEVICE.type):
                    img_embeds = model.encode_image(images)
                    img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)

                    for i in range(len(images)):
                        prompts = generate_prompts(ages[i].item() if isinstance(ages[i], torch.Tensor) else ages[i],
                                                   sexes[i], sites[i])
                        text_embeds = model.encode_text(prompts, Config.DEVICE)
                        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

                        sim_scores = (img_embeds[i].unsqueeze(0) @ text_embeds.t()).squeeze()
                        max_score, max_idx = torch.max(sim_scores, dim=0)

                true_label = labels[i]
                true_idx = Config.CLASS_MAP.get(true_label, 8)
                all_trues.append(true_idx)

                # Trong lúc Val để tìm Best Model, tạm thời lấy lớp có Cosine cao nhất (không dùng threshold)
                pred_idx = max_idx.item()
                all_preds.append(pred_idx)

                probs = sim_scores.cpu().numpy()
                all_probs.append(probs)

        y_true = np.array(all_trues)
        y_pred = np.array(all_preds)
        y_probs = np.array(all_probs)

        # Tính toán Balanced Accuracy
        current_bal_acc = balanced_accuracy_score(y_true, y_pred)
        logger.info(f"Epoch {epoch + 1} - Validation Balanced Acc: {current_bal_acc:.4f}")

        # Kiểm tra Kỷ lục mới
        is_best = current_bal_acc > best_bal_acc
        if is_best:
            best_bal_acc = current_bal_acc
            logger.info(f"🌟 TÌM THẤY MÔ HÌNH TỐT NHẤT MỚI! (Bal Acc: {best_bal_acc:.4f})")
            # Truyền logger vào hàm in để in ra file log thay vì chỉ in ra console
            print_evaluation_table(y_true, y_pred, y_probs, exp_title="EXPERIMENT 3 - CONTRASTIVE VISION-LANGUAGE", logger=logger)

        # Lưu checkpoint (dùng current_bal_acc thế chỗ cho val_loss trong hàm save_checkpoint)
        save_checkpoint(model, optimizer, epoch, current_bal_acc, "EXP3_VL", is_best)


if __name__ == "__main__":
    train_exp3()