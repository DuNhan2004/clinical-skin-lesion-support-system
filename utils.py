import logging
import os
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix, confusion_matrix, roc_auc_score, average_precision_score, balanced_accuracy_score
from config import Config


def get_logger(exp_name):
    Config.setup_dirs()

    logger = logging.getLogger(exp_name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        file_handler = logging.FileHandler(os.path.join(Config.LOG_DIR, f"{exp_name}_training.log"), encoding='utf-8')
        file_formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(file_formatter)
        logger.addHandler(console_handler)

    return logger


def save_checkpoint(model, optimizer, epoch, val_loss, exp_name, is_best=False):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss
    }

    last_path = os.path.join(Config.CHECKPOINT_DIR, f"{exp_name}_last.pth")
    torch.save(checkpoint, last_path)

    if is_best:
        best_path = os.path.join(Config.CHECKPOINT_DIR, f"{exp_name}_best.pth")
        torch.save(checkpoint, best_path)

def print_evaluation_table(y_true, y_pred, y_probs, exp_title="EVALUATION RESULTS", logger=None):
    """
    In hoặc log bảng kết quả đánh giá (Metrics + Confusion Matrix).
    Nếu truyền logger, in qua logger. Nếu không, dùng print.
    """
    def log_or_print(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    log_or_print("\n" + "=" * 80)
    log_or_print(f"📊 BÁO CÁO KẾT QUẢ ĐÁNH GIÁ ({exp_title})")
    log_or_print("=" * 80)

    bal_acc = balanced_accuracy_score(y_true, y_pred)
    log_or_print(f"Balanced Multiclass Accuracy: {bal_acc:.4f} (Mean Recall)\n")

    mcm = multilabel_confusion_matrix(y_true, y_pred, labels=np.arange(9))
    metrics = []
    
    for idx, name in enumerate(Config.CLASS_NAMES):
        tn, fp, fn, tp = mcm[idx].ravel()
        support = tp + fn

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        try:
            auc = roc_auc_score((y_true == idx).astype(int), y_probs[:, idx])
            ap = average_precision_score((y_true == idx).astype(int), y_probs[:, idx])
        except ValueError:
            auc, ap = np.nan, np.nan

        metrics.append([name, float(support), auc, ap, acc, sens, spec, ppv, npv, dice])

    df = pd.DataFrame(metrics,
                      columns=['Class', 'Support', 'AUC', 'Avg Prec', 'Accuracy', 'Sens (Recall)', 'Spec', 'PPV (Prec)',
                               'NPV', 'Dice (F1)'])
    df.set_index('Class', inplace=True)

    macro_avg = df.mean()
    macro_avg['Support'] = df['Support'].sum()
    df.loc['Macro Avg'] = macro_avg

    pd.options.display.float_format = '{:.3f}'.format

    log_or_print("\n" + df.to_string())

    log_or_print("\n" + "=" * 80)
    log_or_print("⬛ CONFUSION MATRIX")
    log_or_print("=" * 80)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(9))
    cm_df = pd.DataFrame(cm, index=Config.CLASS_NAMES, columns=Config.CLASS_NAMES)
    log_or_print("\n" + cm_df.to_string() + "\n")

def compute_class_weights(labels, num_classes, k=1.0):
    """
    Computes class weights for imbalanced datasets.
    
    Formula: weight_i = (N / N_i) ^ k
    where:
      N = total number of samples
      N_i = number of samples in class i
      k = balance factor (k=0 -> no weighting, k=1 -> standard inverse frequency, k>1 -> stronger balancing)
      
    Args:
        labels (list or numpy array): List of class indices.
        num_classes (int): Total number of classes.
        k (float): Smoothing/balancing factor.
        
    Returns:
        class_counts (list): Count of samples per class
        weights_tensor (torch.Tensor): A 1D tensor of length `num_classes` with computed weights.
    """
    labels = list(labels)
    N = len(labels)
    
    class_counts = [labels.count(i) for i in range(num_classes)]
    
    weights = []
    for i in range(num_classes):
        N_i = class_counts[i]
        if N_i == 0:
            weights.append(0.0) # Handle missing classes safely
        else:
            weights.append((N / N_i) ** k)
            
    # Normalize weights (optional but recommended) to have mean=1, 
    # which keeps the loss magnitude similar to unweighted CrossEntropy.
    valid_weights = [w for w in weights if w > 0]
    if len(valid_weights) > 0:
        avg_weight = sum(valid_weights) / len(valid_weights)
        weights = [w / avg_weight for w in weights]
    
    return class_counts, torch.tensor(weights, dtype=torch.float32)