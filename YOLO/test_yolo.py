from ultralytics import YOLO


def test_model():
    print("-" * 40)
    print("Starting Model Evaluation on TEST set (CPU Mode)...")

    # 1. FORCE CPU
    # We explicitly set this to 'cpu' so it never looks for the GPU
    device = 'cpu'
    print("Mode: Testing on CPU")

    # 2. Load the BEST model from your training run
    # Ensure this path matches your actual best.pt file location
    model_path = 'runs/detect/runs/isic_final/lesion_model_cpu/weights/best.pt'

    try:
        model = YOLO(model_path)
        print(f"Model loaded: {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 3. Run Validation on the TEST split
    print("running metrics...")
    try:
        metrics = model.val(
            data='isic.yaml',
            split='test',  # Crucial: Use 'test' set
            device=device,  # Forces CPU
            workers=0,  # Keep 0 for stability
            plots=True  # Save confusion matrices and plots
        )

        print("-" * 40)
        print(f"Test Complete!")
        # Check if metrics are available before printing (prevents crashes if 0 detections)
        if metrics.box.map50 is not None:
            print(f"mAP50 (Accuracy): {metrics.box.map50:.4f}")
            print(f"mAP50-95: {metrics.box.map:.4f}")
            print(f"Precision: {metrics.box.mp:.4f}")
            print(f"Recall: {metrics.box.mr:.4f}")
        else:
            print("No detections were made. Check if your test labels are correct.")

    except Exception as e:
        print(f"Testing failed: {e}")

    # 4. Run Visual Prediction
    print("\nGenerating visual examples...")
    try:
        results = model.predict(
            source='yolo_dataset_fixed/test/images',
            max_det=1,  # We only expect 1 lesion per image
            conf=0.25,  # Confidence threshold
            save=True,  # Save the images
            device=device,  # Forces CPU
            project='runs/isic_test_visuals',
            name='predictions'
        )
        print("Visual predictions saved to: runs/isic_test_visuals/predictions")
    except Exception as e:
        print(f"Prediction failed: {e}")


if __name__ == '__main__':
    test_model()