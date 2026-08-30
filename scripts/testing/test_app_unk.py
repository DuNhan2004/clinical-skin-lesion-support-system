import os
import sys

# Setup paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from app.inference import AI_Pipeline
from config import Config


def test_unk_image():
    # Model paths
    yolo_path = os.path.join(
        Config.CHECKPOINT_DIR, "yolo12n_best.pt"
    )  # Or whatever YOLO model is used
    if not os.path.exists(yolo_path):
        # fallback to standard yolov8n if needed or use yolo12n from YOLO folder
        yolo_path = "YOLO/yolo12n.pt"

    vit_path = os.path.join(Config.CHECKPOINT_DIR, "EXP4_ViT_ViM_best.pth")
    vim_path = os.path.join(Config.CHECKPOINT_DIR, "EXP4_ViT_ViM_vim_params.pt")

    print("Initializing AI Pipeline...")
    pipeline = AI_Pipeline(yolo_path, vit_path, vim_path)

    test_image_path = "test_unk.jpg"
    print(f"\n--- Testing with image: {test_image_path} ---")

    # 1. Detection
    print("Running Detection...")
    boxes = pipeline.detect_lesions(test_image_path)

    if not boxes:
        print(
            "No lesions detected. (For testing classification, we will use the full image as fallback)"
        )
        # Fallback if YOLO doesn't detect anything, assume center crop
        import cv2

        img = cv2.imread(test_image_path)
        h, w = img.shape[:2]
        boxes = [[int(w / 2), int(h / 2), int(min(w, h) * 0.8), int(min(w, h) * 0.8)]]

    for i, box in enumerate(boxes):
        print(f"\nEvaluating Box {i + 1}: {box}")

        # 2. Classification & ViM OOD Detection
        label, conf, vim_score = pipeline.classify_crop(test_image_path, box)

        print(f"Result -> Label: {label}")
        print(f"Confidence: {conf:.4f}")
        print(f"ViM Score: {vim_score:.4f} (Threshold: {pipeline.vim_threshold})")


if __name__ == "__main__":
    test_unk_image()
