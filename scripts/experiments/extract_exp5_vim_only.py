import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from config import Config
from models import ViT_384_ViM
from pipeline import get_standard_dataloaders
from scripts.experiments.train_exp5 import compute_vim_parameters, get_vit_384_transforms
from utils import get_logger


def extract_exp5_vim():
    experiment_name = "EXP5_ViT_384_ViM"
    logger = get_logger(f"{experiment_name}_Extract")
    device = Config.DEVICE

    logger.info("Loading dataloader...")
    train_loader, _ = get_standard_dataloaders()
    train_loader.dataset.transform = get_vit_384_transforms()

    logger.info("Loading the best EXP5 model...")
    model = ViT_384_ViM(num_classes=9).to(device)

    best_path = os.path.join(Config.CHECKPOINT_DIR, f"{experiment_name}_best.pth")
    if not os.path.exists(best_path):
        logger.error("Model weights were not found: %s", best_path)
        return

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    logger.info("Computing ViM parameters...")
    vim_params = compute_vim_parameters(model, train_loader, device, logger)

    vim_path = os.path.join(Config.CHECKPOINT_DIR, f"{experiment_name}_vim_params.pt")
    torch.save(vim_params, vim_path)
    logger.info("Saved ViM parameters to %s", vim_path)


if __name__ == "__main__":
    extract_exp5_vim()
