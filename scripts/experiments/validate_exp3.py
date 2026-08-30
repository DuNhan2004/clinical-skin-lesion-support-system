import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from config import Config
from models import Proposed_VisionLanguage
from utils import print_evaluation_table


# ==========================================
# DATASET WITH METADATA (FOR VAL & TEST)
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

        # 1. Age: Is a number, cast to float. PyTorch bundles float (including NaN) into Tensor very easily.
        age = row.get("age_approx", np.nan)
        age = float(age)

        # 2. Sex & Site: Are strings. Use empty string "" if missing data.
        sex = row.get("sex")
        sex = str(sex) if pd.notna(sex) else ""

        site = row.get("anatom_site_general")
        site = str(site) if pd.notna(site) else ""

        # 3. Label: Is a string. Use 'UNK' if missing data.
        label = "UNK"  # Safe default value
        for c in Config.CLASS_NAMES:
            # Scan through columns 'MEL', 'NV', 'BCC'...
            # If any column has value 1.0 (or number 1), assign that column name as actual label
            if row.get(c, 0.0) in [1.0, 1]:
                label = c
                break

        return image, age, sex, site, label


# ==========================================
# FUNCTION TO GENERATE DYNAMIC PROMPT FROM METADATA
# ==========================================
def generate_prompts(age, sex, site):
    age_str = f"{int(age)} years old" if pd.notna(age) else "unknown age"

    # Convert gender to English
    if sex == "male":
        sex_str = "male"
    elif sex == "female":
        sex_str = "female"
    else:
        sex_str = "unknown gender"

    site_str = site if pd.notna(site) else "unknown location"

    # Only generate 8 prompts for 8 known classes in English
    prompts = [
        f"An image of a {c} lesion on a {sex_str} patient, {age_str}, located at {site_str}."
        for c in Config.CLASS_NAMES[:8]
    ]
    return prompts


# ==========================================
# THRESHOLDING PROCESS (VALIDATION)
# ==========================================
def compute_threshold_val(val_loader, model, device):
    print("\nCalculating Max Cosine Similarity on Validation set...")
    model.eval()
    val_max_scores = []

    with torch.no_grad():
        for images, ages, sexes, sites, _ in tqdm(val_loader, desc="Validation Thresholding"):
            images = images.to(device)
            with autocast(device_type=device.type):
                img_embeds = model.encode_image(images)
                img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)

                for i in range(len(images)):
                    prompts = generate_prompts(
                        ages[i].item() if isinstance(ages[i], torch.Tensor) else ages[i],
                        sexes[i],
                        sites[i],
                    )
                    text_embeds = model.encode_text(prompts, device)
                    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

                    sim_scores = (img_embeds[i].unsqueeze(0) @ text_embeds.t()).squeeze()
                    val_max_scores.append(sim_scores.max().item())

    threshold_p5 = np.percentile(val_max_scores, 5)
    mu = np.mean(val_max_scores)
    sigma = np.std(val_max_scores)
    threshold_gauss = mu - 2 * sigma

    print(f"5th Percentile Threshold: {threshold_p5:.4f}")
    print(f"Gauss Threshold (mu - 2*sigma): {threshold_gauss:.4f}")
    return threshold_p5


# ==========================================
# EVALUATION PROCESS (TEST)
# ==========================================
def evaluate_test_set(test_loader, model, threshold, device):
    print(f"\nStarting evaluation on Test set with UNK Threshold = {threshold:.4f}...")
    model.eval()

    all_preds = []
    all_trues = []
    all_probs = []

    with torch.no_grad():
        for images, ages, sexes, sites, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            with autocast(device_type=device.type):
                img_embeds = model.encode_image(images)
                img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)

                for i in range(len(images)):
                    prompts = generate_prompts(
                        ages[i].item() if isinstance(ages[i], torch.Tensor) else ages[i],
                        sexes[i],
                        sites[i],
                    )
                    text_embeds = model.encode_text(prompts, device)
                    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

                    sim_scores = (img_embeds[i].unsqueeze(0) @ text_embeds.t()).squeeze()
                    max_score, max_idx = torch.max(sim_scores, dim=0)

            # --- Convert actual label to ID ---
            true_label = labels[i]
            true_idx = Config.CLASS_MAP.get(
                true_label, 8
            )  # If unknown label not in 8 classes -> Assign 8 (UNK)
            all_trues.append(true_idx)

            # --- Convert prediction to ID ---
            if max_score.item() < threshold:
                pred_idx = 8  # UNK
            else:
                pred_idx = max_idx.item()
            all_preds.append(pred_idx)

            # --- Build 9-dimensional y_probs vector for metrics ---
            probs = np.zeros(9)
            probs[:8] = sim_scores.cpu().numpy()  # 8 standard classes receive Cosine scores
            probs[8] = 1.0 - max_score.item()  # UNK class receives inverse score of Max Cosine
            all_probs.append(probs)

    y_true = np.array(all_trues)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)

    # Call your table printing function
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP3")


if __name__ == "__main__":
    transform_eval = transforms.Compose(
        [
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    df_val_main = pd.read_csv(os.path.join(Config.BASE_DATA_DIR, "val", "val.csv"))
    df_val_meta = pd.read_csv(os.path.join(Config.BASE_DATA_DIR, "val", "val_metadata.csv"))
    df_val = pd.merge(df_val_main, df_val_meta, on="image")
    val_dataset = ISIC_Eval_Dataset(
        df_val, os.path.join(Config.BASE_DATA_DIR, "val"), transform=transform_eval
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.EXP3_VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )

    df_test_main = pd.read_csv(os.path.join(Config.BASE_DATA_DIR, "test", "test.csv"))
    df_test_meta = pd.read_csv(os.path.join(Config.BASE_DATA_DIR, "test", "test_metadata.csv"))
    df_test = pd.merge(df_test_main, df_test_meta, on="image")
    test_dataset = ISIC_Eval_Dataset(
        df_test, os.path.join(Config.BASE_DATA_DIR, "test"), transform=transform_eval
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.EXP3_VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )

    model = Proposed_VisionLanguage(embed_dim=512, queue_size=512).to(Config.DEVICE)
    weight_path = os.path.join(Config.CHECKPOINT_DIR, "EXP3_VL_best.pth")

    if os.path.exists(weight_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Successfully loaded EXP3 Model.")
    else:
        print("Weights file not found. Need to run train_exp3.py first.")
        exit()

    best_threshold = compute_threshold_val(val_loader, model, Config.DEVICE)
    evaluate_test_set(test_loader, model, best_threshold, Config.DEVICE)
