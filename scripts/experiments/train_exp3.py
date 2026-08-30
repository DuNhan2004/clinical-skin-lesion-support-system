import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from config import Config
from models import Proposed_VisionLanguage
from utils import get_logger, print_evaluation_table, save_checkpoint


# ==========================================
# DATASET SPECIFIC FOR TRAIN VISION-LANGUAGE (WITH CAPTION)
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
        img_name = row["image"] + ".jpg"
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        caption = row["caption"]
        return image, caption


# ==========================================
# DATASET SPECIFIC FOR VAL/TEST (WITH METADATA)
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
        img_name = row["image"] + ".jpg"
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # 1. Age: Is numeric, cast to float. PyTorch easily batches float (including NaN) into Tensor.
        age = row.get("age_approx", np.nan)
        age = float(age)

        # 2. Sex & Site: Are strings. Use empty string "" if missing data.
        sex = row.get("sex")
        sex = str(sex) if pd.notna(sex) else ""

        site = row.get("anatom_site_general")
        site = str(site) if pd.notna(site) else ""

        # 3. Label: Is string. Use 'UNK' if missing data.
        label = "UNK"  # Safe default value
        for c in Config.CLASS_NAMES:
            # Scan through columns 'MEL', 'NV', 'BCC'...
            # If any column has value 1.0 (or 1), assign that column name as actual label
            if row.get(c, 0.0) in [1.0, 1]:
                label = c
                break

        return image, age, sex, site, label


def generate_prompts(age, sex, site):
    age_str = f"{int(age)} years old" if pd.notna(age) else "unknown age"
    sex_str = "Male" if sex == "male" else ("Female" if sex == "female" else "unknown gender")
    site_str = site if pd.notna(site) else "unknown site"

    prompts = [
        f"An image of {c} lesion on a {sex_str} patient, {age_str}, {site_str} region."
        for c in Config.CLASS_NAMES
    ]
    return prompts


# ==========================================
# MAIN TRAINING LOOP
# ==========================================
def train_exp3():
    logger = get_logger("EXP3_Contrastive_VL")
    base_data_dir = Config.BASE_DATA_DIR

    # 1. Load Train Data
    df_train_main = pd.read_csv(os.path.join(base_data_dir, "train", "train.csv"))
    df_train_cap = pd.read_csv(os.path.join(base_data_dir, "train", "train_captions.csv"))
    df_train = pd.merge(df_train_main, df_train_cap, on="image")

    transform_train = transforms.Compose(
        [
            transforms.Resize((384, 384)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = ISIC_VL_Dataset(
        df_train, os.path.join(base_data_dir, "train"), transform=transform_train
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.EXP3_BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )

    # 2. Load Validation Data (Used for Zero-shot Inference)
    df_val_main = pd.read_csv(os.path.join(base_data_dir, "val", "val.csv"))
    df_val_meta = pd.read_csv(os.path.join(base_data_dir, "val", "val_metadata.csv"))
    df_val = pd.merge(df_val_main, df_val_meta, on="image")

    transform_eval = transforms.Compose(
        [
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_dataset = ISIC_Eval_Dataset(
        df_val, os.path.join(base_data_dir, "val"), transform=transform_eval
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.EXP3_VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )

    # 3. Initialize Model
    model = Proposed_VisionLanguage(embed_dim=512, queue_size=512).to(Config.DEVICE)

    # =========================================================================
    # TRANSFER LEARNING FROM EXP 2 TO EXP 3
    # =========================================================================
    exp2_weight_path = os.path.join(Config.CHECKPOINT_DIR, "EXP2_Metric_Margin_0.3_best.pth")

    if os.path.exists(exp2_weight_path):
        logger.info("Loading weights (Transfer Learning) from EXP 2...")

        # Load weights file (use weights_only=False if facing old security errors)
        checkpoint = torch.load(exp2_weight_path, map_location=Config.DEVICE, weights_only=True)

        # Get weights dictionary of EXP2
        state_dict = checkpoint["model_state_dict"]

        # Load into EXP3 model. strict=False ensures that PubMedBERT and Queue layers
        # not present in EXP2 are ignored and do not cause Crash errors.
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

        logger.info("Successfully loaded ConvNeXt image feature extractor from EXP 2!")
    else:
        logger.warning(
            f"File {exp2_weight_path} not found. Initializing ConvNeXt with default ImageNet."
        )
    # =========================================================================

    # 4. Initialize Optimizer (Declared after Model received new weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.EXP3_WEIGHT_DECAY
    )

    logger.info("Starting EXP3 training: Contrastive Vision-Language (AMP fp16 & Memory Bank)")

    best_bal_acc = 0.0  # Change tracking metric to Balanced Accuracy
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
                        prompts = generate_prompts(
                            ages[i].item() if isinstance(ages[i], torch.Tensor) else ages[i],
                            sexes[i],
                            sites[i],
                        )
                        text_embeds = model.encode_text(prompts, Config.DEVICE)
                        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

                        sim_scores = (img_embeds[i].unsqueeze(0) @ text_embeds.t()).squeeze()
                        max_score, max_idx = torch.max(sim_scores, dim=0)

                true_label = labels[i]
                true_idx = Config.CLASS_MAP.get(true_label, 8)
                all_trues.append(true_idx)

                # During Val to find Best Model, temporarily take class with highest Cosine (no threshold)
                pred_idx = max_idx.item()
                all_preds.append(pred_idx)

                probs = sim_scores.cpu().numpy()
                all_probs.append(probs)

        y_true = np.array(all_trues)
        y_pred = np.array(all_preds)
        y_probs = np.array(all_probs)

        # Calculate Balanced Accuracy
        current_bal_acc = balanced_accuracy_score(y_true, y_pred)
        logger.info(f"Epoch {epoch + 1} - Validation Balanced Acc: {current_bal_acc:.4f}")

        # Check for new record
        is_best = current_bal_acc > best_bal_acc
        if is_best:
            best_bal_acc = current_bal_acc
            logger.info(f"FOUND NEW BEST MODEL! (Bal Acc: {best_bal_acc:.4f})")
            # Pass logger to print function to print to log file instead of just console
            print_evaluation_table(
                y_true,
                y_pred,
                y_probs,
                exp_title="EXPERIMENT 3 - CONTRASTIVE VISION-LANGUAGE",
                logger=logger,
            )

        # Save checkpoint (use current_bal_acc in place of val_loss in save_checkpoint function)
        save_checkpoint(model, optimizer, epoch, current_bal_acc, "EXP3_VL", is_best)


if __name__ == "__main__":
    train_exp3()
