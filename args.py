# ==============================================================================
# FILE: args.py
# DESC: Argument definitions for the FairD-PFL codebase.
# ==============================================================================
import argparse
import torch

def str2bool(v):
    """Parse boolean-like arguments from strings."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Invalid boolean value.')

def get_args():
    """Define and parse command line arguments."""
    main_parser = argparse.ArgumentParser(description="FairD-PFL (MICCAI submission code)")
    
    # --- Experiment and logging ---
    main_parser.add_argument('--exp_name', type=str, default=None, help='Experiment name for logging (auto if None).')
    main_parser.add_argument('--seed', type=int, default=42, help='Global random seed.')

    # --- Dataset ---
    main_parser.add_argument('--hdf5_path', type=str, 
                             default='../data/ABIDE.hdf5', 
                             help='Path to the HDF5 dataset.')
    main_parser.add_argument('--return_dataset_keys', type=str, nargs='+',
                             default=['fc_partial_aal', 'h2_feat_aal', 'fc_partial_cc200', 'h2_feat_cc200', 'label', 'gender'],
                             help='Dataset keys returned by the dataloader.')
    
    # --- Data split ---
    main_parser.add_argument('--subject_split', type=str2bool, default=True, help='Split by subject ID when needed.')
    main_parser.add_argument('--k_folds', type=int, default=5, help='Number of folds for K-fold cross validation.')
    main_parser.add_argument('--val_split_ratio', type=float, default=0.2, help='Validation ratio when k_folds=0.')

    # --- Federated learning ---
    main_parser.add_argument('--target_sites', type=str, default=None,
                             help='Optional space-separated site list. If omitted, use all sites in HDF5.')
    main_parser.add_argument('--num_rounds', type=int, default=100, help='Number of global communication rounds.')
    main_parser.add_argument('--frac_clients', type=float, default=0.7, help='Fraction of clients sampled each round.')

    # --- Local training ---
    main_parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Training device (cuda or cpu).')
    main_parser.add_argument('--enableAMP', type=str2bool, nargs='?', const=True, default=False,
                             help='Enable automatic mixed precision (AMP).')
    main_parser.add_argument('--best_model_metric', type=str, default='Accuracy', 
                             choices=['Accuracy', 'F1', 'AUC', 'Specificity', 'Sensitivity', 'Loss', 'DP_Gender', 'EO_Gender'],
                             help='Metric used to select the best model (default: Accuracy).')
    main_parser.add_argument('--local_epochs', type=int, default=10, help='Local epochs per client.')
    main_parser.add_argument('--batch_size', type=int, default=32, help='Local batch size.')
    main_parser.add_argument('--optimizer', type=str, default='adam', choices=['sgd', 'adam'], help='Optimizer for local training.')
    main_parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (default: 1e-4).')
    # NOTE: num_rois values are inferred from HDF5 at runtime
    
    # --- LR scheduler ---
    main_parser.add_argument('--lr_policy', type=str, default='cosine', choices=['step', 'cosine', 'plateau', 'none'], help='LR scheduler policy.')
    main_parser.add_argument('--step_size', type=int, default=30, help='Step size for step LR scheduler.')
    main_parser.add_argument('--gamma', type=float, default=0.1, help='LR decay factor for step/plateau schedulers.')
    main_parser.add_argument('--T_max', type=int, default=100, help='Max iterations for cosine scheduler (usually num_rounds).')
    main_parser.add_argument('--eta_min', type=float, default=1e-6, help='Minimum LR for cosine scheduler.')
    main_parser.add_argument('--patience', type=int, default=10, help='Patience for plateau scheduler.')

    # --- FairD-PFL regularization ---
    main_parser.add_argument('--ditto_fairness_lambda', type=float, default=10.0,
                             help='Fairness loss weight applied to personalized models.')
    main_parser.add_argument('--ditto_mu_prox_base', type=float, default=0.1,
                             help='Proximal regularization base coefficient.')
    main_parser.add_argument('--ditto_mu_kl_base', type=float, default=0.1,
                             help='KL distillation coefficient for personalized model.')
    main_parser.add_argument('--ditto_alpha_div_ewma_beta', type=float, default=0.9,
                             help='EWMA smoothing for divergence-based alpha.')
    main_parser.add_argument('--ditto_alpha_min', type=float, default=0.01,
                             help='Lower bound for dynamic alpha.')

    # --- Model size knobs ---
    main_parser.add_argument('--h1_mlp_hidden_dim', type=int, default=256, help='Hidden dim for H1-MLP branch.')
    main_parser.add_argument('--h1_mlp_out_dim', type=int, default=128, help='Output dim for H1-MLP branch.')
    main_parser.add_argument('--h1_mlp_dropout', type=float, default=0.5, help='Dropout for H1-MLP branch.')

    main_parser.add_argument('--h2_t_dim', type=int, default=32, help='Transformer model dim for H2 branch.')
    main_parser.add_argument('--h2_t_heads', type=int, default=4, help='Number of transformer heads for H2 branch.')
    main_parser.add_argument('--h2_t_depth', type=int, default=2, help='Number of transformer layers for H2 branch.')
    main_parser.add_argument('--h2_t_dropout', type=float, default=0.1, help='Dropout for H2 branch.')

    main_parser.add_argument('--fusion_mlp_hidden_dim', type=int, default=512, help='Hidden dim for fusion MLP.')
    main_parser.add_argument('--fusion_mlp_out_dim', type=int, default=256, help='Output dim for fusion MLP.')

    main_parser.add_argument('--classifier_hidden_dim', type=int, default=256, help='Hidden dim for classifier MLP.')
    main_parser.add_argument('--classifier_dropout', type=float, default=0.5, help='Dropout for classifier MLP.')

    # --- Information bottleneck ---
    main_parser.add_argument('--lambda_a_ib', type=float, default=0.01, help='Weight for H(Z1)+H(Z2) IB term.')
    main_parser.add_argument('--lambda_mi_z1_z2', type=float, default=0.01, help='Weight for I(Z1;Z2) IB term.')
    main_parser.add_argument('--lambda_c_fused_ib', type=float, default=0.01, help='Weight for fused IB term.')

    # --- Other ---
    main_parser.add_argument('--verbose', action='store_true', help='Show verbose tqdm progress bars.')
        
    args = main_parser.parse_args()
    
    # --- Initialize ROI defaults (will be overwritten by data_loader.get_data_stats) ---
    args.global_sparse_matrices_aal = {}
    args.global_sparse_matrices_cc200 = {}
    args.num_rois_aal = 116  # Default AAL ROI count
    args.num_rois_cc200 = 190  # Default CC200 ROI count
    args.num_rois = 116  # Default to AAL
    
    return args

