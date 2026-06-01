import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
from config import Config
from pipeline import get_standard_dataloaders, get_test_dataloader
from models import ViT_384_CrossAtt_ViM # <--- GỌI MODEL MỚI
from utils import print_evaluation_table
from scripts.experiments.validate_exp5 import get_vit_384_transforms, compute_unk_threshold_vim, inference_test_with_vim

def run_evaluation_exp6():
    print(f"Đang sử dụng thiết bị: {Config.DEVICE}")

    _, val_loader = get_standard_dataloaders()
    test_loader = get_test_dataloader()

    vit_transform = get_vit_384_transforms()
    val_loader.dataset.transform = vit_transform
    test_loader.dataset.transform = vit_transform

    # KHỞI TẠO MODEL MỚI
    model = ViT_384_CrossAtt_ViM(num_classes=9, shallow_layer=3, deep_layer=10).to(Config.DEVICE)

    EXP_NAME = "EXP6_ViT_384_CrossAtt_ViM" # <--- ĐỔI TÊN EXP
    weight_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_best.pth')
    vim_path = os.path.join(Config.CHECKPOINT_DIR, f'{EXP_NAME}_vim_params.pt')

    if os.path.exists(weight_path) and os.path.exists(vim_path):
        checkpoint = torch.load(weight_path, map_location=Config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        vim_params = torch.load(vim_path, map_location=Config.DEVICE, weights_only=False)
        print("✅ Đã load pre-trained weights và ViM parameters cho EXP6.")
    else:
        raise FileNotFoundError("⚠️ Thiếu file weights hoặc ViM params. Chạy train_exp6.py trước.")

    # Các hàm logic tính ViM score import từ validate_exp5 chạy y hệt vì feature vector f được thiết kế chuẩn
    unk_threshold = compute_unk_threshold_vim(val_loader, model, vim_params, Config.DEVICE)
    
    # LƯU THRESHOLD VÀO FILE JSON ĐỂ APP SỬ DỤNG
    import json
    threshold_path = os.path.join(Config.CHECKPOINT_DIR, "vim_threshold.json")
    with open(threshold_path, "w") as f:
        json.dump({"threshold": float(unk_threshold)}, f)
    print(f"💾 Đã lưu Threshold ({unk_threshold:.4f}) vào {threshold_path}")

    y_true, y_pred, y_probs = inference_test_with_vim(test_loader, model, vim_params, unk_threshold, Config.DEVICE)
    
    print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION METRICS - EXP6 (CrossAtt + ViM)")

if __name__ == "__main__":
    run_evaluation_exp6()
