# ==============================================================================
# FILE: data_loader.py
# DESC: Minimal dataloader for FairD-PFL (AAL + CC200, H1/H2 features only).
# ==============================================================================
import h5py
import numpy as np
from collections import defaultdict

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.covariance import ledoit_wolf
from tqdm import tqdm


def _compute_partial_np(bold_signal):
    """Compute partial correlation with Ledoit-Wolf shrinkage."""
    if bold_signal is None or bold_signal.shape[0] < 2:
        return None

    n = bold_signal.shape[1]
    bold_clean = np.nan_to_num(bold_signal, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        cov, _ = ledoit_wolf(bold_clean)
        cov = (cov + cov.T) / 2.0

        jitter = 1e-8
        for _ in range(5):
            try:
                np.linalg.cholesky(cov + np.eye(n) * jitter)
                cov = cov + np.eye(n) * jitter
                break
            except np.linalg.LinAlgError:
                jitter *= 10
        else:
            cov = cov + np.eye(n) * 1e-4

        precision = np.linalg.inv(cov)
        diag_precision = np.diag(precision)
        diag_sqrt = np.sqrt(np.where(diag_precision > 1e-6, diag_precision, 1e-6))
        d_inv_sqrt = 1.0 / np.outer(diag_sqrt, diag_sqrt)
        pcorr = -precision * d_inv_sqrt
        np.fill_diagonal(pcorr, 1.0)
        pcorr = np.clip(pcorr, -1.0, 1.0)
        pcorr = np.nan_to_num(pcorr, nan=0.0)
        return pcorr.astype(np.float32)
    except Exception:
        return None


def _get_upper_triu_np(matrix):
    """Return the upper-triangular vector (k=1)."""
    if matrix is None:
        return None
    n = matrix.shape[0]
    if n < 2:
        return np.array([], dtype=np.float32)
    triu_indices = np.triu_indices(n, k=1)
    return matrix[triu_indices].astype(np.float32)


def _get_triangles_np(fc_matrix_pearson, fc_matrix_partial):
    """Compute H2 features (triangles) from Pearson and partial matrices."""
    if fc_matrix_pearson is None or fc_matrix_partial is None:
        return None
    n = fc_matrix_pearson.shape[0]
    try:
        mat_abs_pearson = np.abs(fc_matrix_pearson)
        mat_pow_3_pearson = np.linalg.matrix_power(mat_abs_pearson, 3)
        h2_pearson = np.diag(mat_pow_3_pearson)
    except Exception:
        h2_pearson = np.zeros(n)
    try:
        mat_abs_partial = np.abs(fc_matrix_partial)
        mat_pow_3_partial = np.linalg.matrix_power(mat_abs_partial, 3)
        h2_partial = np.diag(mat_pow_3_partial)
    except Exception:
        h2_partial = np.zeros(n)
    h2_features = np.stack([h2_pearson, h2_partial], axis=-1).flatten()
    return h2_features.astype(np.float32)


class sFCDataset(Dataset):
    """sFC dataset with on-the-fly feature extraction for FairD-PFL."""

    def __init__(self, hdf5_path, scan_ids_list, return_keys, scan_to_label, scan_to_subject, scan_to_gender, logger, args):
        self.hdf5_path = hdf5_path
        self.scan_ids = scan_ids_list
        self.return_keys = set(return_keys)
        self.logger = logger
        self.args = args

        self.cache = {}
        self.labels = [scan_to_label[sid] for sid in scan_ids_list] if scan_to_label else []
        self.genders = [scan_to_gender[sid] for sid in scan_ids_list] if scan_to_gender else []
        self.subject_ids_per_sample = [scan_to_subject[sid] for sid in scan_ids_list] if scan_to_subject else []

        self.required_bold_views = set()
        if any(k.endswith('_aal') for k in self.return_keys):
            self.required_bold_views.add('AAL')
        if any(k.endswith('_cc200') for k in self.return_keys):
            self.required_bold_views.add('CC200')

    def __len__(self):
        return len(self.scan_ids)

    def _compute_pearson(self, bold_signal):
        if bold_signal is None or bold_signal.shape[0] < 2:
            return None
        with np.errstate(divide='ignore', invalid='ignore'):
            fc = np.corrcoef(bold_signal.T)
        fc = np.nan_to_num(fc, nan=0.0)
        return fc.astype(np.float32)

    def _compute_partial(self, bold_signal, scan_id, view_name):
        pcorr = _compute_partial_np(bold_signal)
        if pcorr is None:
            self.logger.error(f"[DataCheck] Scan {scan_id} ({view_name}): partial correlation failed.")
            n = bold_signal.shape[1] if bold_signal is not None else 0
            return np.zeros((n, n), dtype=np.float32)
        return pcorr

    def _load_bold_data(self, scan_id):
        loaded = {}
        if not self.required_bold_views:
            return loaded
        try:
            with h5py.File(self.hdf5_path, 'r') as f:
                if scan_id not in f:
                    self.logger.error(f"Scan {scan_id} not found in HDF5.")
                    return {}
                for view in self.required_bold_views:
                    if view in f[scan_id]:
                        loaded[view] = f[scan_id][view][:]
                    else:
                        self.logger.warning(f"BOLD view '{view}' missing in {scan_id}.")
                        loaded[view] = None
        except Exception as e:
            self.logger.error(f"Failed to load BOLD for {scan_id}: {e}")
            return {}
        return loaded

    def __getitem__(self, idx):
        scan_id = self.scan_ids[idx]
        return_data = {}
        sample_cache = {}

        def get_bold_aal():
            if 'bold_aal' not in sample_cache:
                sample_cache['bold_aal'] = self._load_bold_data(scan_id).get('AAL')
            return sample_cache['bold_aal']

        def get_bold_cc200():
            if 'bold_cc200' not in sample_cache:
                sample_cache['bold_cc200'] = self._load_bold_data(scan_id).get('CC200')
            return sample_cache['bold_cc200']

        def get_p_aal():
            if 'p_aal' not in sample_cache:
                sample_cache['p_aal'] = self._compute_pearson(get_bold_aal())
            return sample_cache['p_aal']

        def get_r_aal():
            if 'r_aal' not in sample_cache:
                sample_cache['r_aal'] = self._compute_partial(get_bold_aal(), scan_id, 'AAL')
            return sample_cache['r_aal']

        def get_p_cc200():
            if 'p_cc200' not in sample_cache:
                sample_cache['p_cc200'] = self._compute_pearson(get_bold_cc200())
            return sample_cache['p_cc200']

        def get_r_cc200():
            if 'r_cc200' not in sample_cache:
                sample_cache['r_cc200'] = self._compute_partial(get_bold_cc200(), scan_id, 'CC200')
            return sample_cache['r_cc200']

        for key in self.return_keys:
            cache_key = (scan_id, key)
            if cache_key in self.cache:
                return_data[key] = self.cache[cache_key]
                continue

            val = None
            if key == 'label':
                val = torch.tensor(self.labels[idx], dtype=torch.long)
            elif key == 'gender':
                val = torch.tensor(self.genders[idx], dtype=torch.long)
            elif key == 'sub_id':
                val = self.subject_ids_per_sample[idx]
            elif key == 'fc_partial_aal':
                r_aal = get_r_aal()
                n = self.args.num_rois_aal
                triu = _get_upper_triu_np(r_aal)
                if triu is None:
                    m = n * (n - 1) // 2
                    val = torch.zeros(m, dtype=torch.float32)
                else:
                    val = torch.from_numpy(triu)
            elif key == 'h2_feat_aal':
                h2_feat = _get_triangles_np(get_p_aal(), get_r_aal())
                n = self.args.num_rois_aal
                val = torch.from_numpy(h2_feat) if h2_feat is not None else torch.zeros(n * 2, dtype=torch.float32)
            elif key == 'fc_partial_cc200':
                r_cc200 = get_r_cc200()
                n = self.args.num_rois_cc200
                triu = _get_upper_triu_np(r_cc200)
                if triu is None:
                    m = n * (n - 1) // 2
                    val = torch.zeros(m, dtype=torch.float32)
                else:
                    val = torch.from_numpy(triu)
            elif key == 'h2_feat_cc200':
                h2_feat = _get_triangles_np(get_p_cc200(), get_r_cc200())
                n = self.args.num_rois_cc200
                val = torch.from_numpy(h2_feat) if h2_feat is not None else torch.zeros(n * 2, dtype=torch.float32)
            else:
                self.logger.warning(f"Unknown return key: '{key}'")

            if val is not None:
                self.cache[cache_key] = val
                return_data[key] = val

        return return_data


def get_data_stats(args, full_client_datasets, logger):
    """Infer ROI sizes from the first available sample."""
    if not full_client_datasets:
        logger.error("No valid client datasets.")
        return args

    first_client_id = list(full_client_datasets.keys())[0]
    full_dataset = full_client_datasets[first_client_id]

    if len(full_dataset) == 0:
        logger.error("First client dataset is empty.")
        return args

    try:
        first_scan_id = full_dataset.scan_ids[0]
        with h5py.File(args.hdf5_path, 'r') as f:
            if 'AAL' in f[first_scan_id]:
                args.num_rois_aal = f[first_scan_id]['AAL'].shape[1]
                logger.info(f"Detected AAL ROI count: {args.num_rois_aal}")
            else:
                logger.warning("AAL view not found in the first sample.")

            if 'CC200' in f[first_scan_id]:
                args.num_rois_cc200 = f[first_scan_id]['CC200'].shape[1]
                logger.info(f"Detected CC200 ROI count: {args.num_rois_cc200}")
            else:
                logger.warning("CC200 view not found in the first sample.")
    except Exception as e:
        logger.error(f"Failed to infer ROI sizes from HDF5: {e}")

    if args.num_rois_aal == 0 and args.num_rois_cc200 == 0:
        logger.error("Both AAL and CC200 ROI sizes are zero.")

    return args


def create_kfold_splits(args, full_client_datasets, logger):
    """Create subject-level K-fold splits for each client."""
    logger.info(f"--- Creating {args.k_folds}-fold CV splits per client ---")
    if args.k_folds <= 1:
        logger.error("k_folds must be > 1 for K-fold splits.")
        return {}

    client_splits = {}
    for cid, dataset in full_client_datasets.items():
        if not hasattr(dataset, 'subject_ids_per_sample') or len(dataset.subject_ids_per_sample) == 0:
            logger.warning(f"Client {cid} has no subject IDs; skip K-fold split.")
            continue

        subj_ids = np.array(dataset.subject_ids_per_sample)
        labels = np.array(dataset.labels)
        unique_subj = np.unique(subj_ids)
        if len(unique_subj) < args.k_folds:
            logger.error(f"Client {cid} has fewer subjects ({len(unique_subj)}) than k ({args.k_folds}).")
            continue

        subj_label_map = {}
        for s in unique_subj:
            mask = (subj_ids == s)
            sub_labels = labels[mask]
            vals, counts = np.unique(sub_labels, return_counts=True)
            subj_label_map[s] = int(vals[np.argmax(counts)])

        subj_list = np.array(list(subj_label_map.keys()))
        subj_label_list = np.array([subj_label_map[s] for s in subj_list])

        skf = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
        folds = []
        for train_idx, val_idx in skf.split(subj_list, subj_label_list):
            train_subj = subj_list[train_idx].tolist()
            val_subj = subj_list[val_idx].tolist()
            folds.append((train_subj, val_subj))

        client_splits[cid] = folds
        logger.info(f"  Client {cid}: {len(folds)} folds, subjects={len(subj_list)}")

    return client_splits


def _parse_target_sites(target_sites_str, logger):
    if not target_sites_str:
        return None
    sites = target_sites_str.strip().split()
    if not sites:
        return None
    return set(sites)


def get_client_datasets(args, logger):
    """Load client datasets for federated training (one client per site)."""
    logger.info("--- Loading federated client datasets ---")

    try:
        scan_to_site, scan_to_label, scan_to_subject, scan_to_gender = _build_scan_index(args.hdf5_path, logger)
        if not scan_to_site:
            raise FileNotFoundError("No valid scans found in HDF5.")
    except Exception as e:
        logger.error(f"Failed to build scan index: {e}")
        return {}, {}

    target_sites = _parse_target_sites(args.target_sites, logger)

    site_to_scans = {}
    for scan_id, site_id in scan_to_site.items():
        if target_sites is not None and site_id not in target_sites:
            continue
        site_to_scans.setdefault(site_id, []).append(scan_id)

    if not site_to_scans:
        logger.error("No sites matched the selection criteria.")
        return {}, {}

    logger.info(f"Selected sites: {sorted(site_to_scans.keys())}")

    full_client_datasets = {}
    for client_id, site_id in enumerate(sorted(site_to_scans.keys())):
        scan_ids = site_to_scans[site_id]
        logger.info(f"  Client {client_id} (site '{site_id}'): {len(scan_ids)} scans")
        try:
            client_dataset = sFCDataset(
                args.hdf5_path,
                scan_ids,
                args.return_dataset_keys,
                scan_to_label,
                scan_to_subject,
                scan_to_gender,
                logger,
                args,
            )
            if len(client_dataset) > 0:
                full_client_datasets[client_id] = client_dataset
            else:
                logger.warning(f"  Client {client_id} has an empty dataset.")
        except Exception as e:
            logger.error(f"  Failed to load client {client_id}: {e}")

    if not full_client_datasets:
        logger.error("No client datasets loaded.")
        return {}, {}

    logger.info(f"--- Loaded {len(full_client_datasets)} clients. ---")
    return full_client_datasets, {}


def collate_fn_scn(batch_list):
    """Collate function returning (features_dict, labels, genders)."""
    if not batch_list:
        return None, None, None

    batched_data = defaultdict(list)
    labels_list = []
    genders_list = []

    for data_dict in batch_list:
        if not isinstance(data_dict, dict):
            continue
        if 'label' in data_dict:
            labels_list.append(data_dict['label'])
        if 'gender' in data_dict:
            genders_list.append(data_dict['gender'])
        for key, value in data_dict.items():
            if key in ['label', 'gender', 'sub_id']:
                continue
            batched_data[key].append(value)

    final_batch = {}
    for key, value_list in batched_data.items():
        if not value_list:
            final_batch[key] = None
            continue
        first_item = value_list[0]
        if isinstance(first_item, torch.Tensor):
            final_batch[key] = torch.stack(value_list)
        else:
            final_batch[key] = value_list

    labels_tensor = torch.stack(labels_list) if labels_list and isinstance(labels_list[0], torch.Tensor) else None
    genders_tensor = torch.stack(genders_list) if genders_list and isinstance(genders_list[0], torch.Tensor) else None
    return final_batch, labels_tensor, genders_tensor


def _build_scan_index(hdf5_path, logger):
    scan_to_site = {}
    scan_to_label = {}
    scan_to_subject = {}
    scan_to_gender = {}
    try:
        with h5py.File(hdf5_path, 'r') as f:
            logger.info(f"Scanning HDF5 metadata... {len(f.keys())} entries found.")
            for scan_id in tqdm(f.keys(), desc="Indexing HDF5"):
                try:
                    site_id = f[scan_id]['SiteID'][()].decode('utf-8')
                    label = f[scan_id]['label'][()] - 1
                    sub_id = str(f[scan_id]['SubID'][()])
                    gender_raw = f[scan_id].get('Gender', -1)
                    if isinstance(gender_raw, h5py.Dataset):
                        gender_raw = gender_raw[()]
                    gender = int(gender_raw) - 1

                    scan_to_site[scan_id] = site_id
                    scan_to_label[scan_id] = label
                    scan_to_subject[scan_id] = sub_id
                    scan_to_gender[scan_id] = gender
                except KeyError as e:
                    logger.warning(f"Scan {scan_id} missing field {e}; skipped.")
                    continue
    except (FileNotFoundError, IOError) as e:
        logger.error(f"Failed to read HDF5 '{hdf5_path}': {e}")
        raise e

    return scan_to_site, scan_to_label, scan_to_subject, scan_to_gender
