# Clinical Decision Support System for Skin Lesion Detection and Classification Using Edge Computing

**Project Overview**
This project presents an offline desktop application designed to assist in skin lesion diagnosis. The system is built to run locally on clinical hardware, which helps maintain patient data privacy (HIPAA/GDPR compliance) and avoids the latency of cloud-based APIs. The primary focus of this work is improving clinical safety through Out-of-Distribution (OOD) detection, allowing the system to flag unknown or unrepresented pathologies for manual review rather than forcing an incorrect classification.

## 1. System Architecture

The pipeline processes images through four main stages:

* **Lesion Localization (YOLO12n):** A YOLO12n model predicts bounding box coordinates to isolate the lesion from the surrounding skin.
  
  ![Naive vs Smart Cropping](figures/fig_yolo_naive_vs_smart.png)

* **Preprocessing:** The system detects and removes dermatoscope borders. The cropped image is then padded onto a square canvas using the mean skin color to maintain the original aspect ratio without introducing artificial edges.
  
  ![Artifact Removal Pipeline](figures/fig_artifact_pipeline.png)
  ![Preprocessing Visualization](figures/full_preprocess_visualization.png)

* **Classification (Vision Transformer):** A Vision Transformer (`vit_base_patch16_384`) extracts features from the cropped image. A Cross-Layer Attention mechanism was implemented to fuse features from both shallow and deep transformer blocks.

* **OOD Detection (ViM):** Before classification, the Virtual-logit Matching (ViM) algorithm calculates the geometric distance of the input features against the training data distribution. If the score falls below a set threshold, the system flags the lesion as "Unknown" (OOD) and halts automatic classification.
  
  ![OOD Safety Mechanism](figures/fig_ood_safety.png)

## 2. Data Preparation

The models were trained on specific subsets of public and clinical data:

* **Object Detection:** Used 2,594 images from the ISIC 2018 dataset. Binary segmentation masks were converted into YOLO bounding box annotations.
* **Classification:** Combined the ISIC 2019 and Derm12345 datasets. To address class imbalance, the majority class (Melanocytic Nevus) was undersampled by 40%, and minority classes were oversampled using data augmentation.
  
  ![Class Distribution](figures/class_distribution.png)
  ![Major Classes](figures/fig_major_classes.png)

* **OOD Evaluation:** The testing phase utilized an independent set of 8,238 images, which included 2,047 "Unknown" (UNK) samples to explicitly test the OOD detection threshold.

## 3. Results and Limitations

The evaluation highlights a specific trade-off between anomaly detection and overall classification accuracy:

* **Localization Performance:** The YOLO12n model achieved an $\text{mAP}_{50}$ of 0.9852 with an inference time of 1.87 milliseconds.
  
  ![YOLO Comparison Plot](figures/yolo_comparison_plot.png)

* **OOD Detection Improvement:** The primary improvement in this project is the OOD sensitivity. The ViM framework successfully identified 644 out of 2,047 UNK samples (Recall: 0.315), providing a safety mechanism that standard softmax-based models lack.
  
  ![Unknown Detected Grid](figures/unk_detected_grid.png)

* **Classification Accuracy Trade-off:** Enforcing a strict OOD rejection threshold lowered the overall Balanced Multiclass Accuracy to 0.5555. The system currently struggles to consistently classify specific minority classes, such as Actinic Keratosis (AK) and Squamous Cell Carcinoma (SCC).
* **Future Work:** Further research is required to improve the overall classification accuracy and precision, particularly for underrepresented diseases, without compromising the OOD detection capabilities.

## 4. Software Implementation

The system was packaged as a practical, offline application for clinical use:

![Application Interface](figures/application_screenshot.png)

* **Infrastructure:** Developed in Python and PyQt6 as a standalone executable.
* **Processing Time:** The end-to-end inference process takes 67.8 milliseconds per image.
  
  ![Inference Time Comparison](figures/inference_time_comparison.png)

* **Human-in-the-Loop (HITL):** The interface allows physicians to manually redraw bounding boxes or override diagnoses. Manual adjustments trigger a background re-classification that updates in 40 milliseconds.
* **Reporting:** The application can generate a standard PDF report combining the visual annotations and patient metadata.
# clinical-skin-lesion-support-system
