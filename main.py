# ==============================================================================
# FILE: main.py
# DESC: Entry point for FairD-PFL training (default: K-fold CV).
# ==============================================================================
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from args import get_args
from data_loader import create_kfold_splits, get_client_datasets, get_data_stats
from models.FairDPFL import FairDPFLServer
from modules.FairDPFLModel import FairDPFLModel
from utils import format_time, make_logger, setup_seed

def summarize_metrics(metrics_list, logger, title_prefix=""):
    """Summarize a list of metric dicts and log the results."""
    if not metrics_list:
        return {}
    
    summary = {}
    all_keys = set().union(*(d.keys() for d in metrics_list))
    
    for key in sorted(list(all_keys)):
        # Only aggregate scalars; skip lists such as confusion matrices.
        values = [m[key] for m in metrics_list if key in m and isinstance(m[key], (int, float, np.number)) and np.isfinite(m[key])]
        if values:
            summary[key] = {'mean': np.mean(values), 'std': np.std(values)}
    
    if logger:
        logger.info(f"--- {title_prefix} Summary ---")
        for key, stats in summary.items():
            logger.info(f"  - {key}: {stats['mean']:.4f} ± {stats['std']:.4f}")
            
    return summary

def summarize_client_metrics(client_metrics_list, logger, title_prefix=""):
    """Summarize client metrics across folds and log the results."""
    if not client_metrics_list:
        return {}
        
    final_client_results = {}
    # Step 1: collect per-client metrics across folds.
    client_metrics_across_folds = defaultdict(lambda: defaultdict(list))
    for fold_client_perf in client_metrics_list:
        for client_id, metrics in fold_client_perf.items():
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float, np.number)) and np.isfinite(value):
                    client_metrics_across_folds[client_id][metric_name].append(value)
    
    # Step 2: compute mean/std for each client metric.
    for client_id, client_data in client_metrics_across_folds.items():
        final_client_results[client_id] = {}
        for metric_name, values in client_data.items():
            if values:
                final_client_results[client_id][metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values)
                }
    
    if logger:
        logger.info(f"--- {title_prefix} Client Summary ---")
        for client_id, stats in sorted(final_client_results.items()):
            log_str = f"  - Client {client_id}: "
            key_metrics_log = {k: v for k, v in stats.items() if k in ['Accuracy', 'Loss', 'DP_Gender', 'EO_Gender']}
            log_str += " | ".join([f"{k}: {v['mean']:.4f} ± {v['std']:.4f}" for k, v in key_metrics_log.items()])
            logger.info(log_str)
            
    return final_client_results

def run_k_fold(args, main_logger, main_log_dir, full_client_datasets):
    """Run K-fold cross-validation (default training mode)."""
    main_start_time = time.time()
    main_logger.info(f"--- Start {args.k_folds}-fold cross validation ---")
    
    client_kfold_splits = create_kfold_splits(args, full_client_datasets, main_logger)
    if not client_kfold_splits:
        main_logger.error("Failed to create K-fold splits for any client. Abort.")
        return

    # Initialize collection lists
    all_folds_global_metrics = []
    all_folds_global_client_metrics = []
    all_folds_personalized_metrics = []
    all_folds_personalized_client_metrics = []

    for k in range(args.k_folds):
        fold_start_time = time.time()
        fold_logger, fold_log_dir = make_logger(args, fold_num=k + 1, base_log_dir=main_log_dir)
        fold_logger.info(f"------ Fold {k+1}/{args.k_folds} ------")
        
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=os.path.join(fold_log_dir, 'tensorboard'))
        except ImportError:
            fold_logger.warning("TensorBoard is not available.")
            writer = None
            
        train_datasets, val_datasets = {}, {}
        for client_id, splits in client_kfold_splits.items():
            train_subj_ids, val_subj_ids = splits[k]
            full_dataset = full_client_datasets[client_id]
            
            train_indices = [i for i, sid in enumerate(full_dataset.subject_ids_per_sample) if sid in train_subj_ids]
            val_indices = [i for i, sid in enumerate(full_dataset.subject_ids_per_sample) if sid in val_subj_ids]

            train_datasets[client_id] = torch.utils.data.Subset(full_dataset, train_indices)
            val_datasets[client_id] = torch.utils.data.Subset(full_dataset, val_indices)

        global_model = FairDPFLModel(args).to(args.device)

        server = FairDPFLServer(
            args=args,
            global_model=global_model,
            train_datasets=train_datasets,
            val_datasets=val_datasets,
            logger=fold_logger,
            writer=writer,
            log_dir=fold_log_dir
        )
        server.train()
        
        best_metrics_path = os.path.join(fold_log_dir, 'best_metrics.json')
        if os.path.exists(best_metrics_path):
            with open(best_metrics_path, 'r') as f:
                fold_results = json.load(f)
                
                # Collect global results
                if 'global' in fold_results:
                    all_folds_global_metrics.append(fold_results['global']['best_performance'])
                    all_folds_global_client_metrics.append(fold_results['global']['client_performance'])

                # Collect personalized results
                if 'personalized' in fold_results:
                    all_folds_personalized_metrics.append(fold_results['personalized']['best_performance'])
                    all_folds_personalized_client_metrics.append(fold_results['personalized']['client_performance'])
        
        if writer: writer.close()
        
        fold_end_time = time.time()
        fold_logger.info(f"--- Fold {k+1} completed. Time: {format_time(fold_end_time - fold_start_time)} ---")

    if not all_folds_global_metrics and not all_folds_personalized_metrics:
        main_logger.error("No valid results from any fold; summary skipped.")
        return

    # --- Summarize ---
    final_global_summary = summarize_metrics(all_folds_global_metrics, main_logger, "Global Model")
    final_global_client_summary = summarize_client_metrics(all_folds_global_client_metrics, main_logger, "Global Model")
    
    final_personalized_summary = summarize_metrics(all_folds_personalized_metrics, main_logger, "Personalized Model")
    final_personalized_client_summary = summarize_client_metrics(all_folds_personalized_client_metrics, main_logger, "Personalized Model")
    
    # Write summary to JSON
    final_json_output = {
        'summary': {
            'global': final_global_summary,
            'personalized': final_personalized_summary,
            'global_client': final_global_client_summary,
            'personalized_client': final_personalized_client_summary
        },
        'raw_data': {
            'global': all_folds_global_metrics,
            'personalized': all_folds_personalized_metrics,
            'global_client': all_folds_global_client_metrics,
            'personalized_client': all_folds_personalized_client_metrics
        }
    }
    
    with open(os.path.join(main_log_dir, 'final_kfold_results.json'), 'w') as f:
        json.dump(final_json_output, f, indent=4, ensure_ascii=False)

    main_end_time = time.time()
    main_logger.info(f"--- K-fold CV finished. Total time: {format_time(main_end_time - main_start_time)} ---")

def main():
    """Parse arguments and launch FairD-PFL training."""
    args = get_args()
    
    logger, log_dir = make_logger(args)
    
    logger.info(f"PyTorch version: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    logger.info(f"Device: {args.device}")
    
    setup_seed(args.seed)
    logger.info(f"Global seed set to: {args.seed}")

    with open(os.path.join(log_dir, 'config.json'), 'w') as f:
        args_dict = vars(args)
        json.dump(args_dict, f, indent=4, default=lambda o: '<not serializable>', ensure_ascii=False)
        
    full_client_datasets, _ = get_client_datasets(args, logger)
    if not full_client_datasets:
        logger.error("No client datasets loaded. Abort.")
        return

    args = get_data_stats(args, full_client_datasets, logger)
    if args.num_rois == 0:
        logger.error("Failed to infer ROI sizes from data. Abort.")
        return

    if args.k_folds < 2:
        logger.error("k_folds must be >= 2 for FairD-PFL default evaluation.")
        return

    run_k_fold(args, logger, log_dir, full_client_datasets)

if __name__ == '__main__':
    main()

