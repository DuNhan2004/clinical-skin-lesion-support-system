import sys
import os
import torch
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from config import Config
from models import ViT_384_ViM
from pipeline import get_standard_dataloaders
from scripts.experiments.train_exp5 import compute_vim_parameters, get_vit_384_transforms
from utils import get_logger

def extract_exp5_vim():
    EXP_NAME = "EXP5_ViT_384_ViM"
    logger = get_logger(EXP_NAME + "_Extract")
    device = Config.DEVICE
    
    logger.info("Loading Dataloader...")
    train_loader, _ = get_standard_dataloaders()
    train_loader.dataset.transform = get_vit_384_transforms()
    
    logger.info("Loading EXP5 Best Model...")
    model = ViT_384_ViM(num_classes=9).to(device)
    
    best_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_best.pth")
    if not os.path.exists(best_path):
        logger.error(f"Not found weight file: {best_path}")
        return
        
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info("Computing ViM parameters...")
    vim_params = compute_vim_parameters(model, train_loader, device, logger)
    
    vim_path = os.path.join(Config.CHECKPOINT_DIR, f"{EXP_NAME}_vim_params.pt")
    torch.save(vim_params, vim_path)
    logger.info(f"Saved ViM params at: {vim_path}")

if __name__ == "__main__":
    extract_exp5_vim()
 vim_path)
    logger.info(f"💾 Đã lưu thành công ViM params tại: {vim_path}")

if __name__ == "__main__":
    extract_exp5_vim()
