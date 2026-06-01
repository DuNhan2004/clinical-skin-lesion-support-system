import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
from utils import compute_class_weights

def main():
    print("========================================")
    print("  WEIGHTED CROSS ENTROPY LOSS EXAMPLE")
    print("========================================")

    # 1. Inputs
    labels = [0, 0, 0, 1, 1, 2]
    num_classes = 3
    k = 1.0  # Balance factor

    print("\n--- 1. Input Data ---")
    print("Labels array (e.g., [0, 0, 0, 1, 1, 2]):", labels)
    print("Total classes:", num_classes)
    print(f"Balance factor (k): {k}")
    print("  * k = 0.0 -> No weighting (all weights = 1.0)")
    print("  * k = 1.0 -> Standard inverse class frequency weighting")
    print("  * k > 1.0 -> Stronger penalty/weighting for minority classes")

    # 2. Computation
    # Uses the formula: weight_i = (N / N_i) ^ k
    class_counts, weights_tensor = compute_class_weights(labels, num_classes, k)

    print("\n--- 2. Class Distribution ---")
    for i, count in enumerate(class_counts):
        print(f"Class {i}: {count} samples")

    print("\n--- 3. Computed Weights ---")
    for i, w in enumerate(weights_tensor):
        print(f"Class {i} weight: {w.item():.4f}")

    print("\n--- 4. Final Weight Tensor ---")
    print(f"Tensor passed to PyTorch: {weights_tensor}")

    # 5. PyTorch Integration
    criterion = torch.nn.CrossEntropyLoss(weight=weights_tensor)
    print("\n[SUCCESS] Successfully created torch.nn.CrossEntropyLoss with the computed weights!")

if __name__ == "__main__":
    main()
