from ultralytics import YOLO
import torch
import sys
import os
# ================= CONFIGURATION =================
# Choose your model version here: "v8", "11", "12", or "26"
MODEL_VERSION = "12"

# Map versions to their official weight files
MODEL_MAP = {
    "v8": "yolov8n.pt",  # Released Jan 2023
    "11": "yolo11n.pt",  # Released Sep 2024
    "12": "yolo12n.pt",  # Released Feb 2025 (Attention-centric)
    "26": "yolo26n.pt"  # Released Jan 2026 (NMS-Free, Edge-optimized)
}


# =================================================

def train_cpu(model_key):
    print("-" * 40)
    print(f"Initializing Training for YOLO {model_key} on CPU...")
    print(f"PyTorch Version: {torch.__version__}")

    weight_file = MODEL_MAP.get(model_key)
    if not weight_file:
        print(f"Error: Unknown model version '{model_key}'")
        return

    # 1. Load Model
    # Ultralytics will automatically download the .pt file if not found locally
    print(f"Loading model: {weight_file}...")
    try:
        model = YOLO(weight_file)
    except Exception as e:
        print(
            f"FAILED to load {weight_file}. \nFor YOLOv12, ensure you have the specific support installed.\nError: {e}")
        return

    # 2. Train
    print("Starting Training...")
    try:
        yaml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'isic.yaml'))
        results = model.train(
            data=yaml_path,
            epochs=50,
            imgsz=640,

            device=0,  # <--- Change 'cpu' to 0 (First GPU)
            batch=-1,  # <--- Set to -1 for "Auto-Batch" (finds max GPU fit)
            amp=True,  # <--- Re-enable Mixed Precision (much faster on GPU)
            workers=8,  # <--- Increase for faster data loading

            val=True,
            plots=True,
            project='runs/isic_final',
            name=f'lesion_model_{model_key}_gpu',
            seed=42  # <--- Added explicit seed for reproducibility
        )
        print("🎉 Training Complete!")

        # 3. Validation (Immediate check)
        print("Running final validation...")
        metrics = model.val()
        if hasattr(metrics.box, 'map50'):
            print(f"Final mAP50: {metrics.box.map50}")

    except Exception as e:
        print(f"\nERROR during training: {e}")


if __name__ == '__main__':
    train_cpu("v8")
    train_cpu("11")
    train_cpu("12")
    train_cpu("26")