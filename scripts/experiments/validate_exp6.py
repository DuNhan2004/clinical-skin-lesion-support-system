import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

from config import Config
from models import ViT_384_CrossAtt_ViM  # <--- CALL NEW MODEL
from pipeline import get_standard_dataloaders, get_test_dataloader
from scripts.experiments.validate_exp5 import (
    compute_unk_threshold_vim,
    get_vit_384_transforms,
    inference_test_with_vim,
)
from utils import print_evaluation_table


def run_evaluation_exp6():
    print(f"Using device: {Config.DEVICE}")

    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    vit_transform = get_vit_384_transforms()
    val_loader.dataset.transform = vit_transform
    test_loader.dataset.transform = vit_transform

    # INITIALIZE NEW MODEL
    model = ViT_384_CrossAtt_ViM(num_classes=9, shallow_layer=3, deep_layer=10).to(Config.DEVICE)

    EXP_NAME = "EXP6_ViT_384_CrossAtt_ViM"  # <--- CHANGE EXP NAME
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_best.pth")
    vim_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_vim_params.pt")

    if os.path.exists(weight_path) and os.path.exists(vim_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        vim_params = torch.load(vim_path, map_location=Config.DEVICE, weights_only=False)
        print("Loaded pre-trained weights and ViM parameters for EXP6.")
    else:
        raise FileNotFoundError("Missing weights or ViM params file. Run train_exp6.py first.")

    # The ViM score logic functions imported from validate_exp5 run exactly the same because feature vector f is standardized
    unk_threshold = compute_unk_threshold_vim(val_loader, model, vim_params, Config.DEVICE)

    # SAVE THRESHOLD TO JSON FILE FOR APP TO USE
    import json

    threshold_path = os.path.join(Config.CHECKPOINT_DIR, "vim_threshold.json")
    with open(threshold_path, "w") as f:
        json.dump({"threshold": float(unk_threshold)}, f)
    print(f"Saved Threshold ({unk_threshold:.4f}) to {threshold_path}")

    y_true, y_pred, y_probs = inference_test_with_vim(
        test_loader, model, vim_params, unk_threshold, Config.DEVICE
    )

    print_evaluation_table(
        y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP6 (CrossAtt + ViM)"
    )


if __name__ == "__main__":
    run_evaluation_exp6()
