import sys
import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import cv2
import matplotlib.pyplot as plt
import json
import shutil

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from config import Config
from pipeline import get_test_dataloader
from models import ViT_ViM
from scripts.experiments.validate_exp4 import get_vit_transforms, calculate_vim_score

def main():
    print(f"Using device: {Config.DEVICE}")
    test_loader = get_test_dataloader()
    test_loader.dataset.transform = get_vit_transforms()

    model = ViT_ViM(num_classes=9).to(Config.DEVICE)
    EXP_NAME = "EXP4_ViT_ViM"
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_best.pth')
    vim_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_vim_params.pt')
    threshold_path = os.path.join(Config.CHECKPOINT_DIR, "vim_threshold.json")

    if not (os.path.exists(weight_path) and os.path.exists(vim_path) and os.path.exists(threshold_path)):
        print("Missing weights, vim params, or threshold.")
        return

    checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    vim_params = torch.load(vim_path, map_location=Config.DEVICE, weights_only=True)
    
    with open(threshold_path, "r") as f:
        threshold = json.load(f)["threshold"]
        
    print(f"Loaded threshold: {threshold:.4f}")

    model.eval()
    unk_paths = []
    unk_scores = []
    true_labels = []

    print("\nRunning inference to find UNK images...")
    with torch.no_grad():
        for images, labels_str, img_paths in tqdm(test_loader):
            images = images.to(Config.DEVICE)
            logits, features = model(images)
            vim_scores = calculate_vim_score(logits, features, vim_params)
            
            for i in range(len(vim_scores)):
                if vim_scores[i].item() < threshold:
                    unk_paths.append(img_paths[i])
                    unk_scores.append(vim_scores[i].item())
                    true_labels.append(labels_str[i])
                    
            if len(unk_paths) >= 25: # Stop after finding enough for a grid
                break

    print(f"Found {len(unk_paths)} UNK images.")
    
    if len(unk_paths) == 0:
        print("No UNK images found!")
        return

    # Create a grid of up to 25 images
    n_images = min(len(unk_paths), 25)
    cols = 5
    rows = (n_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes = axes.flatten()
    
    for i in range(n_images):
        img_path = unk_paths[i]
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img)
            axes[i].set_title(f"True: {true_labels[i]}\nScore: {unk_scores[i]:.2f}", fontsize=8)
        axes[i].axis('off')
        
    for j in range(n_images, len(axes)):
        axes[j].axis('off')
        
    plt.tight_layout()
    plt.savefig("unk_detected_grid.png")
    print("Saved grid to unk_detected_grid.png")
    
    # Save one UNK image for testing
    shutil.copy(unk_paths[0], "test_unk.jpg")
    print(f"Saved {unk_paths[0]} to test_unk.jpg for testing.")

if __name__ == "__main__":
    main()
