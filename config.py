import os
import torch

class Config:
    # --------------------------
    # CORE PATHS
    # --------------------------
    # Directory containing global data for the entire project
    BASE_DATA_DIR = r"/media/dunhan/Extreme SSD/pre-thesis/data/2019/dataset_33545_2018_8238_UNK_cropped"
    
    CHECKPOINT_DIR = "checkpoints"
    LOG_DIR = "logs"

    # --------------------------
    # CLASS DEFINITIONS
    # --------------------------
    CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
    CLASS_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    # --------------------------
    # IMAGE PROCESSING
    # --------------------------
    IMG_SIZE = 384
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    # --------------------------
    # HARDWARE & TRAINING PARAMS
    # --------------------------
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data Loader config (Optimized to prevent RAM overflow)
    BATCH_SIZE = 24
    NUM_WORKERS = 10

    # General Hyperparameters
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-2

    # --------------------------
    # EXPERIMENT SPECIFIC PARAMS
    # --------------------------
    EXP1_EPOCHS = 40
    
    EXP5_EPOCHS = 25  # Cập nhật cho đúng logic của bạn
    EXP6_EPOCHS = 30  # EXP6 có thêm Cross-Attention nên có thể cần hội tụ lâu hơn 1 chút
    
    # Thêm cấu hình cho EXP7
    EXP7_EPOCHS = 25
    EXP7_ALPHA = 1.0  # Hệ số cân bằng giữa CE Loss và BCE Loss
    
    # Thêm cấu hình cho EXP8
    EXP8_EPOCHS = 25
    
    EXP2_EPOCHS = 25
    EXP2_MARGIN = 0.5
    
    EXP3_EPOCHS = 50
    EXP3_WEIGHT_DECAY = 1e-4
    EXP3_BATCH_SIZE = 20
    EXP3_VAL_BATCH_SIZE = 12

    @classmethod
    def setup_dirs(cls):
        os.makedirs(cls.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cls.LOG_DIR, exist_ok=True)

    @classmethod
    def set_global_seed(cls, seed=42):
        import random
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

Config.set_global_seed(42)
