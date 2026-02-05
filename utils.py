# ==============================================================================
# FILE: utils.py
# DESC: Utilities for logging, seeding, metrics (including fairness), and helpers.
# ==============================================================================
import torch
import numpy as np
import random
import logging
import os
import time
from datetime import datetime
from collections import OrderedDict
from pathlib import Path
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau

class AverageMeter:
    """Track current value and running average."""
    def __init__(self): self.reset()
    def reset(self): self.val, self.avg, self.sum, self.count = 0, 0, 0, 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        if self.count > 0: self.avg = self.sum / self.count

def get_scheduler(optimizer, args):
    """Create a learning-rate scheduler based on args."""
    if args.lr_policy == "step": return StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.lr_policy == "cosine": return CosineAnnealingLR(optimizer, T_max=args.T_max, eta_min=args.eta_min)
    elif args.lr_policy == "plateau": return ReduceLROnPlateau(optimizer, mode='max', factor=args.gamma, patience=args.patience)
    else: return None

def setup_seed(seed):
    """Set global random seeds for reproducibility."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

class Logger:
    """Logger wrapper for file and console output."""
    def __init__(self, log_path):
        log_name = os.path.basename(log_path); self.log_name = log_name if log_name else "root"; self.out_path = log_path
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
    def init_logger(self):
        logger = logging.getLogger(self.log_name); logger.setLevel(logging.INFO)
        if logger.hasHandlers(): logger.handlers.clear()
        file_handler = logging.FileHandler(self.out_path, 'w', encoding='utf-8'); file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
        console_handler = logging.StreamHandler(); console_handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(file_handler); logger.addHandler(console_handler)
        return logger

def make_logger(args, fold_num=None, base_log_dir=None):
    """Create a logger and its log directory."""
    if base_log_dir is None:
        if not args.exp_name:
            try:
                dir_name = Path(args.hdf5_path).parts[-2]
                parts = dir_name.split('_')
                dataset_suffix = f"{parts[-1]}_{parts[2]}"
            except Exception:
                dataset_suffix = "unknown_dataset"
            args.exp_name = f"FairDPFL_{dataset_suffix}"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S"); exp_title = f"{timestamp}_{args.exp_name}"
        log_dir = os.path.join('logs', exp_title)
    else: log_dir = os.path.join(base_log_dir, f"fold-{fold_num}")
    os.makedirs(log_dir, exist_ok=True); log_path = os.path.join(log_dir, "run.log")
    return Logger(log_path).init_logger(), log_dir

def get_gpu_peak_memory_usage(device):
    """Get peak GPU memory usage (MB) for the given device."""
    if torch.cuda.is_available() and device.type == 'cuda':
        return f"{torch.cuda.max_memory_allocated(device) / (1024 ** 2):.1f} MB"
    return "N/A"

def format_time(seconds):
    """Format seconds as HH:MM:SS."""
    return str(time.strftime("%H:%M:%S", time.gmtime(seconds)))

def average_weights(w):
    """Average a list of state_dicts."""
    w_avg = OrderedDict()
    for key in w[0].keys(): w_avg[key] = torch.stack([d[key].float().cpu() for d in w]).mean(0)
    return w_avg

def weighted_average_weights(w, weights):
    """Compute a weighted average of state_dicts."""
    w_avg = OrderedDict()
    for key in w[0].keys():
        weighted_tensors = [d[key].float().cpu() * weight for d, weight in zip(w, weights)]
        w_avg[key] = torch.stack(weighted_tensors).sum(0)
    return w_avg

def calculate_fairness_metrics(y_true, y_pred, sensitive_attrs):
    """Compute fairness metrics (DP/EO); missing groups default to 0 gap."""
    y_true, y_pred, sensitive_attrs = np.array(y_true), np.array(y_pred), np.array(sensitive_attrs)

    # Demographic Parity (DP)
    group0_mask = (sensitive_attrs == 0)
    group1_mask = (sensitive_attrs == 1)

    prob_pos_group0 = np.mean(y_pred[group0_mask]) if np.any(group0_mask) else np.nan
    prob_pos_group1 = np.mean(y_pred[group1_mask]) if np.any(group1_mask) else np.nan
    
    if np.isnan(prob_pos_group0) or np.isnan(prob_pos_group1):
        dp_diff = 0.0  # If a group is missing, assume no disparity.
    else:
        dp_diff = np.abs(prob_pos_group0 - prob_pos_group1)

    # Equalized Odds (EO)
    # True Positive Rate (Sensitivity) Parity
    tpr_group0_mask = (sensitive_attrs == 0) & (y_true == 1)
    tpr_group1_mask = (sensitive_attrs == 1) & (y_true == 1)

    tpr_group0 = np.mean(y_pred[tpr_group0_mask]) if np.any(tpr_group0_mask) else np.nan
    tpr_group1 = np.mean(y_pred[tpr_group1_mask]) if np.any(tpr_group1_mask) else np.nan
    
    if np.isnan(tpr_group0) or np.isnan(tpr_group1):
        tpr_diff = 0.0
    else:
        tpr_diff = np.abs(tpr_group0 - tpr_group1)

    # False Positive Rate Parity
    fpr_group0_mask = (sensitive_attrs == 0) & (y_true == 0)
    fpr_group1_mask = (sensitive_attrs == 1) & (y_true == 0)

    fpr_group0 = np.mean(y_pred[fpr_group0_mask]) if np.any(fpr_group0_mask) else np.nan
    fpr_group1 = np.mean(y_pred[fpr_group1_mask]) if np.any(fpr_group1_mask) else np.nan
    
    if np.isnan(fpr_group0) or np.isnan(fpr_group1):
        fpr_diff = 0.0
    else:
        fpr_diff = np.abs(fpr_group0 - fpr_group1)

    eo_diff = (tpr_diff + fpr_diff) / 2.0

    return {'DP_Gender': dp_diff, 'EO_Gender': eo_diff}


def calculate_metrics(y_true, y_pred_proba, sensitive_attrs=None):
    """Compute classification metrics with optional fairness metrics."""
    y_true_np = np.array(y_true)
    y_pred_proba_np = np.array(y_pred_proba)

    metrics = {'Accuracy': np.nan, 'F1': np.nan, 'AUC': np.nan, 'Specificity': np.nan, 'Sensitivity': np.nan}
    if sensitive_attrs is not None:
        metrics.update({'DP_Gender': np.nan, 'EO_Gender': np.nan})

    if len(y_true_np) == 0 or len(np.unique(y_true_np)) < 2:
        return metrics

    y_pred_class = np.argmax(y_pred_proba_np, axis=1)

    # Standard metrics
    try: auc = roc_auc_score(y_true_np, y_pred_proba_np[:, 1])
    except (ValueError, IndexError): auc = np.nan
    try:
        cm = confusion_matrix(y_true_np, y_pred_class, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        # Convert confusion matrix to list for JSON serialization
        metrics['ConfusionMatrix'] = cm.tolist()
    except ValueError: 
        specificity, sensitivity, accuracy = np.nan, np.nan, np.nan
        metrics['ConfusionMatrix'] = [[0, 0], [0, 0]]
    
    f1 = f1_score(y_true_np, y_pred_class, zero_division=0)

    metrics.update({'Accuracy': accuracy, 'F1': f1, 'AUC': auc, 'Specificity': specificity, 'Sensitivity': sensitivity})

    # Fairness metrics
    if sensitive_attrs is not None:
        fairness_metrics = calculate_fairness_metrics(y_true_np, y_pred_class, sensitive_attrs)
        metrics.update(fairness_metrics)

    return metrics

