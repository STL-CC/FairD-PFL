# ==============================================================================
# FILE: models/FairDPFL.py
# DESC: FairD-PFL federated personalization with fairness-aware regularization.
# ==============================================================================
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .Base import BaseClient, BaseServer
from utils import (
    AverageMeter,
    calculate_metrics,
    format_time,
    get_gpu_peak_memory_usage,
    get_scheduler,
    average_weights,
)


class FairDPFLClient(BaseClient):
    """Client for FairD-PFL (global + personalized models)."""

    def __init__(self, args, client_id, model, train_dataset, val_dataset, logger, writer):
        super().__init__(args, client_id, model, train_dataset, val_dataset, logger, writer)

        self.p_model = copy.deepcopy(self.model)
        self.optimizer = self._create_optimizer(self.model)
        self.p_optimizer = self._create_optimizer(self.p_model)
        self.scheduler = get_scheduler(self.optimizer, self.args)
        self.p_scheduler = get_scheduler(self.p_optimizer, self.args)

        # Personalization and fairness weights
        self.mu_prox_base = getattr(self.args, 'ditto_mu_prox_base', 0.1)
        self.mu_kl_base = getattr(self.args, 'ditto_mu_kl_base', 0.0)

        # Dynamic alpha (divergence-based)
        self.alpha = 1.0
        self.w_k_prev_round = None
        self.divergence_ewma = 0.0
        self.divergence_beta = getattr(self.args, 'ditto_alpha_div_ewma_beta', 0.9)
        self.alpha_min = getattr(self.args, 'ditto_alpha_min', 0.01)

        # AMP support (optional)
        self.use_amp = getattr(self.args, 'enableAMP', False)
        if self.use_amp and torch.cuda.is_available():
            self.scaler = None
            self.p_scaler = None
            try:
                self.scaler = torch.amp.GradScaler(device_type='cuda')
                self.p_scaler = torch.amp.GradScaler(device_type='cuda')
            except TypeError:
                try:
                    self.scaler = torch.amp.GradScaler()
                    self.p_scaler = torch.amp.GradScaler()
                except Exception:
                    try:
                        self.scaler = torch.cuda.amp.GradScaler()
                        self.p_scaler = torch.cuda.amp.GradScaler()
                    except Exception:
                        self.scaler = None
                        self.p_scaler = None
        else:
            self.scaler = None
            self.p_scaler = None

        if self.mu_kl_base > 0:
            self.distill_criterion = nn.KLDivLoss(reduction='batchmean')

    def evaluate_personalized(self):
        """Evaluate the personalized model (p_model)."""
        return self.evaluate(self.p_model)

    def set_weights(self, weights):
        """Update divergence-based alpha before loading global weights."""
        try:
            if hasattr(self, 'w_k_prev_round') and self.w_k_prev_round is not None:
                divergence = 0.0
                with torch.no_grad():
                    for key, w in weights.items():
                        if key in self.w_k_prev_round:
                            w_prev = self.w_k_prev_round[key]
                            divergence += torch.norm(w.to(self.device) - w_prev.to(self.device), 2) ** 2
                divergence = float(divergence)

                if self.divergence_ewma == 0.0 and divergence > 0:
                    self.divergence_ewma = divergence
                else:
                    self.divergence_ewma = self.divergence_beta * self.divergence_ewma + (1.0 - self.divergence_beta) * divergence

                if self.divergence_ewma > 0:
                    self.alpha = 1.0 / (1.0 + float(self.divergence_ewma))
                else:
                    self.alpha = 1.0
                self.alpha = max(self.alpha_min, float(self.alpha))
        except Exception:
            pass

        self.model.load_state_dict(weights)

    def _create_optimizer(self, model):
        if self.args.optimizer == 'sgd':
            return torch.optim.SGD(model.parameters(), lr=self.args.lr, momentum=0.9)
        if self.args.optimizer == 'adam':
            return torch.optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=1e-4)
        raise ValueError(f"Unsupported optimizer: {self.args.optimizer}")

    def _calculate_fairness_penalty(self, outputs, labels, genders, per_sample_loss):
        """Berk fairness penalty for Equalized Odds (EO)."""
        penalty = torch.tensor(0.0, device=self.device)

        mask_g0_y0 = (genders == 0) & (labels == 0)
        mask_g1_y0 = (genders == 1) & (labels == 0)
        mask_g0_y1 = (genders == 0) & (labels == 1)
        mask_g1_y1 = (genders == 1) & (labels == 1)

        loss_diffs = []
        if mask_g0_y0.sum() > 0 and mask_g1_y0.sum() > 0:
            loss_diffs.append((per_sample_loss[mask_g0_y0].mean() - per_sample_loss[mask_g1_y0].mean()) ** 2)
        if mask_g0_y1.sum() > 0 and mask_g1_y1.sum() > 0:
            loss_diffs.append((per_sample_loss[mask_g0_y1].mean() - per_sample_loss[mask_g1_y1].mean()) ** 2)

        if len(loss_diffs) == 0:
            return penalty, 0.0

        penalty = torch.stack(loss_diffs).sum()
        disparity_metric = penalty.sqrt().item()
        return penalty, disparity_metric

    def train(self, global_round):
        if self.train_dataloader is None:
            return None, 0.0

        self.model.train()
        self.p_model.train()
        criterion = nn.CrossEntropyLoss(reduction='none')

        total_loss_g = torch.tensor(0.0, device=self.device)

        for _ in range(self.args.local_epochs):
            for batch in self.train_dataloader:
                if isinstance(batch, tuple) and len(batch) == 3:
                    images, labels, genders = batch
                else:
                    images, labels, genders = batch, None, None

                if labels is None or genders is None:
                    self.logger.warning("DataLoader returned incomplete batch (missing labels/genders).")
                    continue

                labels = labels.to(self.device)
                genders = genders.to(self.device)

                for key in images:
                    if hasattr(images[key], 'to'):
                        images[key] = images[key].to(self.device)

                # 1) Personalized model
                self.p_optimizer.zero_grad()
                for param in self.model.parameters():
                    param.requires_grad = False

                g_logits_for_p = None
                if self.mu_kl_base > 0:
                    with torch.no_grad():
                        g_logits_for_p, _ = self.model(images)

                if self.use_amp:
                    with torch.amp.autocast(device_type='cuda'):
                        p_outputs, p_aux = self.p_model(images)
                        p_per_sample_loss = criterion(p_outputs, labels)
                        p_task_loss = p_per_sample_loss.mean()

                        p_fairness_loss = torch.tensor(0.0, device=self.device)
                        if self.args.ditto_fairness_lambda > 0:
                            p_fairness_loss, _ = self._calculate_fairness_penalty(p_outputs, labels, genders, p_per_sample_loss)

                        p_ib_losses = self.p_model.compute_aux_losses(p_aux)
                        p_ib_loss_total = torch.tensor(0.0, device=self.device)
                        for k, v in p_ib_losses.items():
                            coeff = 0.0
                            if k == 'a_IB':
                                coeff = getattr(self.args, 'lambda_a_ib', 0.0)
                            elif k == 'b_MI_Z1Z2':
                                coeff = getattr(self.args, 'lambda_mi_z1_z2', 0.0)
                            elif k == 'c_FusedIB':
                                coeff = getattr(self.args, 'lambda_c_fused_ib', 0.0)
                            p_ib_loss_total = p_ib_loss_total + coeff * (v if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=self.device))

                        prox_term = 0.0
                        for p_param, g_param in zip(self.p_model.parameters(), self.model.parameters()):
                            prox_term += torch.norm(p_param - g_param, 2) ** 2

                        prox_coeff = (self.mu_prox_base * self.alpha) / 2.0
                        total_loss_p = p_task_loss + self.args.ditto_fairness_lambda * p_fairness_loss + prox_coeff * prox_term + p_ib_loss_total

                        if self.mu_kl_base > 0 and g_logits_for_p is not None:
                            p_soft = torch.softmax(p_outputs, dim=1)
                            g_log_soft = torch.log_softmax(g_logits_for_p, dim=1)
                            distill_loss = self.distill_criterion(g_log_soft, p_soft)
                            total_loss_p = total_loss_p + (self.mu_kl_base * self.alpha) * distill_loss

                    if self.p_scaler is not None:
                        self.p_scaler.scale(total_loss_p).backward()
                        self.p_scaler.step(self.p_optimizer)
                        self.p_scaler.update()
                    else:
                        total_loss_p.backward()
                        self.p_optimizer.step()
                else:
                    p_outputs, p_aux = self.p_model(images)
                    p_per_sample_loss = criterion(p_outputs, labels)
                    p_task_loss = p_per_sample_loss.mean()

                    p_fairness_loss = torch.tensor(0.0, device=self.device)
                    if self.args.ditto_fairness_lambda > 0:
                        p_fairness_loss, _ = self._calculate_fairness_penalty(p_outputs, labels, genders, p_per_sample_loss)

                    p_ib_losses = self.p_model.compute_aux_losses(p_aux)
                    p_ib_loss_total = torch.tensor(0.0, device=self.device)
                    for k, v in p_ib_losses.items():
                        coeff = 0.0
                        if k == 'a_IB':
                            coeff = getattr(self.args, 'lambda_a_ib', 0.0)
                        elif k == 'b_MI_Z1Z2':
                            coeff = getattr(self.args, 'lambda_mi_z1_z2', 0.0)
                        elif k == 'c_FusedIB':
                            coeff = getattr(self.args, 'lambda_c_fused_ib', 0.0)
                        p_ib_loss_total = p_ib_loss_total + coeff * (v if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=self.device))

                    prox_term = 0.0
                    for p_param, g_param in zip(self.p_model.parameters(), self.model.parameters()):
                        prox_term += torch.norm(p_param - g_param, 2) ** 2

                    prox_coeff = (self.mu_prox_base * self.alpha) / 2.0
                    total_loss_p = p_task_loss + self.args.ditto_fairness_lambda * p_fairness_loss + prox_coeff * prox_term + p_ib_loss_total

                    if self.mu_kl_base > 0 and g_logits_for_p is not None:
                        p_soft = torch.softmax(p_outputs, dim=1)
                        g_log_soft = torch.log_softmax(g_logits_for_p, dim=1)
                        distill_loss = self.distill_criterion(g_log_soft, p_soft)
                        total_loss_p = total_loss_p + (self.mu_kl_base * self.alpha) * distill_loss

                    total_loss_p.backward()
                    self.p_optimizer.step()

                for param in self.model.parameters():
                    param.requires_grad = True

                # 2) Global/local model
                self.optimizer.zero_grad()

                if self.use_amp:
                    with torch.amp.autocast(device_type='cuda'):
                        outputs, aux = self.model(images)
                        per_sample_loss = criterion(outputs, labels)
                        task_loss = per_sample_loss.mean()

                        ib_losses = self.model.compute_aux_losses(aux)
                        ib_loss_total = torch.tensor(0.0, device=self.device)
                        for k, v in ib_losses.items():
                            coeff = 0.0
                            if k == 'a_IB':
                                coeff = getattr(self.args, 'lambda_a_ib', 0.0)
                            elif k == 'b_MI_Z1Z2':
                                coeff = getattr(self.args, 'lambda_mi_z1_z2', 0.0)
                            elif k == 'c_FusedIB':
                                coeff = getattr(self.args, 'lambda_c_fused_ib', 0.0)
                            ib_loss_total = ib_loss_total + coeff * (v if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=self.device))

                        total_loss_g = task_loss + ib_loss_total

                    if self.scaler is not None:
                        self.scaler.scale(total_loss_g).backward()
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        total_loss_g.backward()
                        self.optimizer.step()
                else:
                    outputs, aux = self.model(images)
                    per_sample_loss = criterion(outputs, labels)
                    task_loss = per_sample_loss.mean()

                    ib_losses = self.model.compute_aux_losses(aux)
                    ib_loss_total = torch.tensor(0.0, device=self.device)
                    for k, v in ib_losses.items():
                        coeff = 0.0
                        if k == 'a_IB':
                            coeff = getattr(self.args, 'lambda_a_ib', 0.0)
                        elif k == 'b_MI_Z1Z2':
                            coeff = getattr(self.args, 'lambda_mi_z1_z2', 0.0)
                        elif k == 'c_FusedIB':
                            coeff = getattr(self.args, 'lambda_c_fused_ib', 0.0)
                        ib_loss_total = ib_loss_total + coeff * (v if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=self.device))

                    total_loss_g = task_loss + ib_loss_total
                    total_loss_g.backward()
                    self.optimizer.step()

        # Cache the last local weights for divergence tracking
        self.w_k_prev_round = copy.deepcopy(self.model.state_dict())

        return self.model.state_dict(), total_loss_g.item()


class FairDPFLServer(BaseServer):
    """Server for FairD-PFL training."""

    def _create_clients(self):
        clients = {}
        for cid, dataset in self.train_datasets.items():
            if dataset is None or len(dataset) == 0:
                continue
            clients[cid] = FairDPFLClient(
                args=self.args,
                client_id=cid,
                model=self.global_model,
                train_dataset=dataset,
                val_dataset=self.val_datasets.get(cid) if self.val_datasets else None,
                logger=self.logger,
                writer=self.writer,
            )
        return clients

    def train(self):
        start_time = time.time()
        self.logger.info("--- Start FairD-PFL training ---")

        for round_idx in range(1, self.args.num_rounds + 1):
            round_start = time.time()
            self.logger.info(f"--- Round {round_idx}/{self.args.num_rounds} ---")

            selected_clients = self._select_clients(round_idx)
            if not selected_clients:
                self.logger.warning("No clients selected in this round.")
                continue

            local_weights = []
            local_losses = []
            data_sizes = []

            for cid in selected_clients:
                client = self.clients[cid]
                client.set_weights(copy.deepcopy(self.global_model.state_dict()))

                updated_weights, loss = client.train(round_idx)
                if updated_weights is None:
                    continue

                local_weights.append(updated_weights)
                local_losses.append(loss)
                data_sizes.append(len(client.train_dataset))

            if not local_weights:
                self.logger.warning("No client updates collected.")
                continue

            # Aggregate
            self.global_model.load_state_dict(average_weights(local_weights))

            # Evaluate global model
            global_metrics, client_perfs = self.evaluate(self.global_model)
            self._log_round_results(global_metrics, client_perfs, round_idx)
            self._check_for_best_model(global_metrics, client_perfs, round_idx, model_type='global')

            if self.writer:
                self.writer.add_scalar('Train/AvgLocalLoss', float(np.mean(local_losses)), round_idx)

            round_end = time.time()
            self.logger.info(f"Round time: {format_time(round_end - round_start)}")

        end_time = time.time()
        self.logger.info(f"Training completed in {format_time(end_time - start_time)}")