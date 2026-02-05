# ==============================================================================
# FILE: Base.py
# DESC: Base client/server classes for federated learning.
# ==============================================================================
import torch
import random
import copy
from tqdm import tqdm
import numpy as np
import time
import json
import os
from sklearn.model_selection import train_test_split

from utils import average_weights, get_gpu_peak_memory_usage, format_time, calculate_metrics, AverageMeter

class BaseClient:
    """Base client class."""
    def __init__(self, args, client_id, model, train_dataset, val_dataset, logger, writer):
        self.args = args
        self.client_id = client_id
        self.device = torch.device(args.device)
        self.model = copy.deepcopy(model).to(self.device)
        
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        
        self.logger = logger
        self.writer = writer
        
        self.train_dataloader = self._create_dataloader(self.train_dataset, shuffle=True)
        self.val_dataloader = self._create_dataloader(self.val_dataset, shuffle=False)
    
    def _create_dataloader(self, dataset, shuffle):
        """Create a DataLoader for the given dataset."""
        if dataset is None or len(dataset) == 0:
            return None

        from data_loader import collate_fn_scn
        return torch.utils.data.DataLoader(
            dataset, 
            batch_size=self.args.batch_size, 
            shuffle=shuffle, 
            num_workers=0,  # num_workers=0 for compatibility
            collate_fn=collate_fn_scn
        )

    def train(self, global_round):
        """Run local training (must be implemented in subclasses)."""
        raise NotImplementedError

    def evaluate(self, model_to_eval):
        """Evaluate a model on the local validation split."""
        if self.val_dataloader is None:
            return None, None, None, {}

        model_to_eval.eval()
        criterion = torch.nn.CrossEntropyLoss()
        
        all_labels, all_preds_proba, all_genders = [], [], []
        total_loss = 0.0

        with torch.no_grad():
            for batch in self.val_dataloader:
                # Expected collate_fn_scn format: (data_dict, labels, genders)
                if isinstance(batch, tuple) and len(batch) == 3:
                    images, labels, genders = batch
                else:
                    # Fallback for legacy formats
                    images, labels, genders = batch, None, None
                
                if labels is None:
                    continue
                
                labels = labels.to(self.device)
                
                # Move tensors to device
                for key in images:
                    if hasattr(images[key], 'to'):
                        images[key] = images[key].to(self.device)
                
                outputs, aux_data = model_to_eval(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * len(labels)

                all_labels.extend(labels.cpu().numpy())
                all_preds_proba.extend(torch.softmax(outputs, dim=1).cpu().numpy())
                if genders is not None:
                    all_genders.extend(genders.cpu().numpy())

        total_samples = len(all_labels)
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        
        metrics = calculate_metrics(all_labels, np.array(all_preds_proba), np.array(all_genders))
        metrics['Loss'] = avg_loss
        
        return all_labels, all_preds_proba, all_genders, metrics

    def set_weights(self, weights):
        """Load model weights from server."""
        self.model.load_state_dict(weights)

class BaseServer:
    """Base server class."""
    def __init__(self, args, global_model, train_datasets, val_datasets, logger, writer, log_dir):
        self.args = args
        self.logger = logger
        self.writer = writer
        self.log_dir = log_dir
        
        self.global_model = global_model
        self.global_model.to(self.args.device)

        self.train_datasets = train_datasets
        if val_datasets is None and args.k_folds == 0:
            self.train_datasets, self.val_datasets = self._split_train_val(train_datasets)
            split_mode = 'subject' if args.subject_split else 'sample'
            logger.info(f"--- Split train/val by {split_mode} ---")
        else:
            self.val_datasets = val_datasets

        self.clients = self._create_clients()
        
        self.metric_to_optimize = args.best_model_metric
        if self.metric_to_optimize.startswith('DP_') or self.metric_to_optimize.startswith('EO_'):
            self.optimization_direction = 'min'
        else:
            self.optimization_direction = 'min' if self.metric_to_optimize == 'Loss' else 'max'
        
        self.best_metric_value = float('inf') if self.optimization_direction == 'min' else float('-inf')
        self.best_metrics_log = {}
        
        # Track best metrics per model type (avoid -inf/-nan in logs).
        self.best_metric_values = { 'global': self.best_metric_value }
        self.best_metrics_logs = { 'global': {} }

    def _split_train_val(self, train_datasets):
        train_sets, val_sets = {}, {}
        for cid, full_dataset in train_datasets.items():
            if len(full_dataset) < 2:
                train_sets[cid], val_sets[cid] = full_dataset, None
                continue
            if self.args.subject_split:
                if not hasattr(full_dataset, 'subject_ids_per_sample'):
                    self.logger.warning(f"Client {cid} does not support subject split; falling back to sample split.")
                    train_size = int((1 - self.args.val_split_ratio) * len(full_dataset))
                    val_size = len(full_dataset) - train_size
                    train_sets[cid], val_sets[cid] = torch.utils.data.random_split(
                        full_dataset, [train_size, val_size],
                        generator=torch.Generator().manual_seed(self.args.seed))
                    continue

                unique_subjects = np.unique(np.array(full_dataset.subject_ids_per_sample))
                if len(unique_subjects) < 2:
                    train_sets[cid], val_sets[cid] = full_dataset, None
                    continue
                
                train_subj, val_subj = train_test_split(unique_subjects, test_size=self.args.val_split_ratio, random_state=self.args.seed)
                train_subj_ids, val_subj_ids = set(train_subj), set(val_subj)
                
                train_indices = [i for i, sid in enumerate(full_dataset.subject_ids_per_sample) if sid in train_subj_ids]
                val_indices = [i for i, sid in enumerate(full_dataset.subject_ids_per_sample) if sid in val_subj_ids]
                
                train_sets[cid] = torch.utils.data.Subset(full_dataset, train_indices)
                val_sets[cid] = torch.utils.data.Subset(full_dataset, val_indices) if val_indices else None
            else:
                train_size = int((1 - self.args.val_split_ratio) * len(full_dataset))
                val_size = len(full_dataset) - train_size
                train_sets[cid], val_sets[cid] = torch.utils.data.random_split(
                    full_dataset, [train_size, val_size],
                    generator=torch.Generator().manual_seed(self.args.seed))
        return train_sets, val_sets

    def _create_clients(self):
        raise NotImplementedError

    def train(self):
        raise NotImplementedError

    def _select_clients(self, round_idx):
        all_client_ids = [cid for cid, ds in self.train_datasets.items() if ds is not None and len(ds) > 0]
        if not all_client_ids: return []
        num_to_select = int(max(1, len(all_client_ids) * self.args.frac_clients))
        return random.sample(all_client_ids, num_to_select)

    def evaluate(self, model_to_eval):
        all_labels, all_preds_proba, all_genders = [], [], []
        client_performances = {}
        weighted_loss = AverageMeter()
        
        eval_clients = {cid: client for cid, client in self.clients.items() if client.val_dataloader is not None}
        eval_pbar = tqdm(eval_clients.items(), desc="  Evaluating clients", ncols=120, leave=False)

        for cid, client in eval_pbar:
            labels, preds_proba, genders, metrics = client.evaluate(model_to_eval)
            if labels is not None:
                all_labels.extend(labels)
                all_preds_proba.extend(preds_proba)
                all_genders.extend(genders)
                client_performances[cid] = metrics
                weighted_loss.update(metrics.get('Loss', 0), len(labels))

        global_metrics = calculate_metrics(all_labels, np.array(all_preds_proba), np.array(all_genders))
        global_metrics['Loss'] = weighted_loss.avg
        return global_metrics, client_performances

    def _log_round_results(self, global_metrics, client_performances, round_idx):
        self.logger.info("--- Evaluation results ---")
        # Filter non-scalar values (e.g., confusion matrices).
        log_str = "Global -> " + " | ".join([f"{k}: {v:.4f}" for k, v in global_metrics.items() 
                                         if isinstance(v, (int, float, np.number)) and np.isfinite(v)])
        self.logger.info(log_str)
        
        for cid, perfs in sorted(client_performances.items()):
            self.logger.info(f"  - Client {cid}: Loss: {perfs.get('Loss', 0):.4f}, Acc: {perfs.get('Accuracy', 0):.4f}")

        if self.writer:
            for name, value in global_metrics.items():
                # Filter non-scalar values
                if isinstance(value, (int, float, np.number)) and np.isfinite(value): 
                    self.writer.add_scalar(f'Global/{name}', value, round_idx)
            
            for metric_name in ['Accuracy', 'Loss', 'DP_Gender', 'EO_Gender']:
                if metric_name in global_metrics:
                    val = global_metrics.get(metric_name, np.nan)
                    if isinstance(val, (int, float, np.number)):
                        scalars_to_plot = {'global': val}
                        for cid, perfs in client_performances.items():
                            c_val = perfs.get(metric_name, np.nan)
                            if isinstance(c_val, (int, float, np.number)):
                                scalars_to_plot[str(cid)] = c_val
                        self.writer.add_scalars(f'Comparison/{metric_name}', scalars_to_plot, round_idx)
                    for cid, perfs in client_performances.items():
                        scalars_to_plot[str(cid)] = perfs.get(metric_name, np.nan)
                    self.writer.add_scalars(f'Comparison/{metric_name}', scalars_to_plot, round_idx)

    def _check_for_best_model(self, global_metrics, client_performances, round_idx, model_type='global'):
        current_metric_value = global_metrics.get(self.metric_to_optimize)
        if current_metric_value is None or not np.isfinite(current_metric_value): return

        # Initialize best value for this model type
        if model_type not in self.best_metric_values:
            self.best_metric_values[model_type] = float('inf') if self.optimization_direction == 'min' else float('-inf')

        best_val = self.best_metric_values[model_type]
        is_better = (self.optimization_direction == 'max' and current_metric_value > best_val) or \
                    (self.optimization_direction == 'min' and current_metric_value < best_val)
        
        if is_better:
            self.best_metric_values[model_type] = current_metric_value
            self.logger.info(f"New best {model_type} model! {self.metric_to_optimize}: {current_metric_value:.4f} (round {round_idx})")

            # Keep global compatibility for single-model progress display
            if model_type == 'global':
                self.best_metric_value = current_metric_value
            
            if model_type == 'global':
                torch.save(self.global_model.state_dict(), os.path.join(self.log_dir, 'best_model.pth'))
            
            self.best_metrics_logs[model_type] = {
                'best_round': round_idx,
                'best_performance': global_metrics,
                'client_performance': client_performances
            }
            
            # Write combined JSON
            combined_log = {}
            
            # New fields
            for m_type, log_data in self.best_metrics_logs.items():
                combined_log[m_type] = log_data

            with open(os.path.join(self.log_dir, 'best_metrics.json'), 'w') as f:
                json.dump(combined_log, f, indent=4, ensure_ascii=False)

