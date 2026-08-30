import os

import pandas as pd
from ultralytics import YOLO

# ================= CONFIGURATION =================
MODELS_TO_TEST = ["v8", "11", "12", "26"]
CSV_OUTPUT_NAME = "yolo_comparison.csv"


# =================================================


def test_model(model_key):
    print("-" * 40)
    print(f"Starting Model Evaluation on TEST set (GPU Mode) for YOLO {model_key}...")

    # 1. FORCE GPU
    device = 0

    # 2. Construct Path (Updated to match your likely folder structure)
    # Check if you have double 'runs' folders or just one.
    # Try the most common path first:
    model_path = rf"C:\Users\DuNhan\PycharmProjects\ContrastiveModel\runs\detect\runs\isic_final\lesion_model_{model_key}_gpu-3\weights\best.pt"

    # Fallback: Check standard path if the above doesn't exist
    if not os.path.exists(model_path):
        model_path = rf"C:\Users\DuNhan\PycharmProjects\ContrastiveModel\runs\detect\runs\isic_final\lesion_model_{model_key}_gpu-3\weights\best.pt"

    if not os.path.exists(model_path):
        print(f"WARNING: Model weights not found at: {model_path}")
        print("Skipping this model...")
        return None

    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

    # 3. Run Validation
    print("Running metrics on TEST set...")
    try:
        yaml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "isic.yaml"))
        metrics = model.val(
            data=yaml_path,
            split="test",
            device=device,
            workers=8,  # Increased for GPU speed
            plots=False,  # faster
        )

        # 4. Extract and RETURN results (This was missing!)
        if metrics.box.map50 is not None:
            # Create a dictionary of the results
            result_data = {
                "Model": f"YOLO{model_key}",
                "mAP50": round(metrics.box.map50, 4),
                "mAP50-95": round(metrics.box.map, 4),
                "Precision": round(metrics.box.mp, 4),
                "Recall": round(metrics.box.mr, 4),
                # Speed (Inference only)
                "Inference_Time_ms": round(metrics.speed["inference"], 2),
            }

            # Print specifically for log
            print(
                f"Captured Data: mAP50={result_data['mAP50']} | Speed={result_data['Inference_Time_ms']}ms"
            )

            # --- CRITICAL FIX: RETURN THE DATA ---
            return result_data

        else:
            print("No detections were made.")
            return None

    except Exception as e:
        print(f"Testing failed: {e}")
        return None

    # (Visual prediction skipped for speed, or you can add it back here,
    # but make sure to return result_data *after* it)


if __name__ == "__main__":
    all_results = []

    # Loop through all versions
    for version in MODELS_TO_TEST:
        data = test_model(version)
        if data:
            all_results.append(data)

    # Create DataFrame and Save
    if all_results:
        print("\n" + "=" * 50)
        print("COMPILATION COMPLETE")

        df = pd.DataFrame(all_results)
        df = df.sort_values(by="mAP50", ascending=False)

        df.to_csv(CSV_OUTPUT_NAME, index=False)
        print(f"Results saved to: {os.path.abspath(CSV_OUTPUT_NAME)}")

        print("-" * 50)
        print(df.to_string(index=False))
        print("-" * 50)
    else:
        print("No results were collected. Please check the 'model_path' in the script.")
