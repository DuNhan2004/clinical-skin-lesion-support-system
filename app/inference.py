import os
import cv2
import logging
import torch
import torch.nn.functional as F
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ultralytics import YOLO

# Add the parent directory to sys.path to import the model definitions
import sys
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from models import ViT_384_CrossAtt_ViM

class AI_Pipeline:
    def __init__(self, yolo_path, vit_path, vim_path):
        self.device = torch.device('cpu')
        #'cuda' if torch.cuda.is_available() else 
        logging.info(f"Loading AI Pipeline on device: {self.device}")
        
        # Load YOLO
        self.yolo_model = YOLO(yolo_path)
        self.yolo_model.to(str(self.device))
        
        # Load ViT+ViM
        self.vit_model = ViT_384_CrossAtt_ViM(num_classes=9, shallow_layer=3, deep_layer=10).to(self.device)
        checkpoint = torch.load(vit_path, map_location=self.device, weights_only=False)
        self.vit_model.load_state_dict(checkpoint['model_state_dict'])
        self.vit_model.eval()
        
        # Load ViM params
        self.vim_params = torch.load(vim_path, map_location=self.device, weights_only=False)
        
        # Constants
        self.class_names = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
        
        # Load dynamic ViM threshold if available
        threshold_path = os.path.join(os.path.dirname(vim_path), "vim_threshold.json")
        if os.path.exists(threshold_path):
            import json
            with open(threshold_path, "r") as f:
                self.vim_threshold = json.load(f).get("threshold", -5.0)
            logging.info(f"Loaded dynamic ViM threshold: {self.vim_threshold}")
        else:
            self.vim_threshold = -5.0  # Placeholder threshold, can be adjusted
            logging.info(f"Using default ViM threshold: {self.vim_threshold}")
        
        # Transforms for ViT (Cropped Box -> 384x384 -> Normalize)
        self.transform = A.Compose([
            A.Resize(384, 384),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def detect_lesions(self, image_path):
        """Runs YOLO detection and returns a list of boxes: [x, y, w, h]"""
        import time
        start_time = time.time()
        logging.info(f"Running YOLO detection on: {image_path}")
        results = self.yolo_model(image_path, device=str(self.device), verbose=False)
        boxes = []
        if len(results) > 0:
            for box in results[0].boxes.xywh:
                x, y, w, h = box.cpu().numpy()
                boxes.append([int(x), int(y), int(w), int(h)])
        elapsed = time.time() - start_time
        logging.info(f"YOLO found {len(boxes)} lesion(s) in {elapsed:.3f}s")
        return boxes

    def calculate_vim_score(self, logits, features):
        feat_mean = self.vim_params['feature_mean'].to(self.device)
        principal_vectors = self.vim_params['principal_vectors'].to(self.device)
        alpha = self.vim_params['alpha'].to(self.device)

        logits_id = logits[:, :8]
        energy = torch.logsumexp(logits_id, dim=1)

        centered_feat = features - feat_mean
        projection = centered_feat @ principal_vectors @ principal_vectors.T
        residual = centered_feat - projection
        residual_norm = torch.norm(residual, p=2, dim=1)

        vim_score = energy - (alpha * residual_norm)
        return vim_score

    def classify_crop(self, image_path, box, save_crop_path=None):
        """Crops the image based on box, runs ViT classification and ViM OOD detection."""
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        x_center, y_center, w, h = box
        x_min = max(0, int(x_center - w / 2))
        y_min = max(0, int(y_center - h / 2))
        x_max = min(image.shape[1], int(x_center + w / 2))
        y_max = min(image.shape[0], int(y_center + h / 2))
        
        crop = image[y_min:y_max, x_min:x_max]
        
        if save_crop_path:
            cv2.imwrite(save_crop_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            
        transformed = self.transform(image=crop)
        tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        import math
        with torch.no_grad():
            logits, features = self.vit_model(tensor)
            probs_id = F.softmax(logits[:, :8], dim=1)
            max_prob, pred_id = torch.max(probs_id, dim=1)
            
            vim_score = self.calculate_vim_score(logits, features).item()
            
            # Check UNK condition based on ViM score
            if vim_score < self.vim_threshold:
                final_label = 'UNK'
                # Map the ViM score to a confidence percentage using a Sigmoid function.
                # If vim_score == threshold, confidence is 50%
                # As vim_score goes lower, confidence approaches 100%
                temperature = 1.0  # Adjust this to make the transition sharper or smoother
                confidence = 1 / (1 + math.exp((vim_score - self.vim_threshold) / temperature))
                
                logging.info(f"Classification result: UNK (Out of Distribution) - ViM Score: {vim_score:.4f} < Threshold: {self.vim_threshold}")
            else:
                final_label = self.class_names[pred_id.item()]
                confidence = max_prob.item()
                logging.info(f"Classification result: {final_label} ({confidence:.4f}) - ViM Score: {vim_score:.4f} >= Threshold: {self.vim_threshold}")
                
        return final_label, confidence, vim_score
