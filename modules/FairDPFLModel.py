# ==============================================================================
# FILE: modules/FairDPFLModel.py
# DESC: Core FairD-PFL model (dual-view, dual-branch, single-stage IB).
# ==============================================================================
import torch.nn as nn

from modules.MVKSN import MVKSN
from modules.Fusion import Fusion_MLP
from modules.Classifier import Classifier_MLP
from modules.Losses import RenyisEntropyEstimator, CLUBEstimator


class FairDPFLModel(nn.Module):
    """
    FairD-PFL model:
      - Dual-view (AAL + CC200)
      - Dual-branch encoder (H1-MLP + H2-Transformer)
      - MLP fusion
      - Optional single-stage IB losses
    """

    def __init__(self, args):
        super().__init__()

        self.args = args

        # ROI sizes are inferred in data_loader.get_data_stats
        self.n_aal = args.num_rois_aal
        self.n_cc200 = args.num_rois_cc200

        if self.n_aal <= 0 or self.n_cc200 <= 0:
            raise ValueError("ROI sizes are invalid. Please check the HDF5 file.")

        # Encoders for each view
        self.encoder_aal = MVKSN(args=args, num_rois=self.n_aal, use_h1=True, use_h2=True)
        self.encoder_cc200 = MVKSN(args=args, num_rois=self.n_cc200, use_h1=True, use_h2=True)

        z1_dim = self.encoder_aal.out_features
        z2_dim = self.encoder_cc200.out_features

        # Fusion (MLP)
        self.fusion = Fusion_MLP(
            in_features_z1=z1_dim,
            in_features_z2=z2_dim,
            hidden_dim=args.fusion_mlp_hidden_dim,
            out_dim=args.fusion_mlp_out_dim,
            dropout=args.classifier_dropout,
        )
        fused_dim = self.fusion.out_features

        # Classifier
        self.classifier = Classifier_MLP(
            in_features=fused_dim,
            hidden_features=args.classifier_hidden_dim,
            out_features=2,
            dropout=args.classifier_dropout,
        )

        # Optional IB losses
        self.lambda_a_ib = args.lambda_a_ib
        self.lambda_mi_z1_z2 = args.lambda_mi_z1_z2
        self.lambda_c_fused_ib = args.lambda_c_fused_ib

        if self.lambda_a_ib > 0:
            self.loss_entropy = RenyisEntropyEstimator()
        if self.lambda_mi_z1_z2 > 0:
            self.loss_mi_z1_z2 = CLUBEstimator(z1_dim, z2_dim, hidden_dim=z1_dim)
        if self.lambda_c_fused_ib > 0:
            self.loss_club_z_z1 = CLUBEstimator(fused_dim, z1_dim, hidden_dim=z1_dim)
            self.loss_club_z_z2 = CLUBEstimator(fused_dim, z2_dim, hidden_dim=z2_dim)

    def forward(self, data_dict):
        """Forward pass.

        Expected keys in data_dict:
          - fc_partial_aal, h2_feat_aal
          - fc_partial_cc200, h2_feat_cc200
        """
        x_h1_aal = data_dict.get('fc_partial_aal')
        x_h2_aal = data_dict.get('h2_feat_aal')
        x_h1_cc200 = data_dict.get('fc_partial_cc200')
        x_h2_cc200 = data_dict.get('h2_feat_cc200')

        feat_aal = self.encoder_aal(fc_partial=x_h1_aal, h2_feat=x_h2_aal)
        feat_cc200 = self.encoder_cc200(fc_partial=x_h1_cc200, h2_feat=x_h2_cc200)

        fused_feat = self.fusion(feat_aal, feat_cc200)
        logits = self.classifier(fused_feat)

        aux_data = {"Z1": feat_aal, "Z2": feat_cc200, "Z": fused_feat}
        return logits, aux_data

    def compute_aux_losses(self, aux_data):
        """Compute optional IB losses.

        Returns a dict that may include:
          - a_IB: H(Z1) + H(Z2)
          - b_MI_Z1Z2: I(Z1; Z2) upper bound
          - c_FusedIB: I(Z; Z1) + I(Z; Z2) upper bounds
        """
        losses = {}
        if self.lambda_a_ib == 0 and self.lambda_mi_z1_z2 == 0 and self.lambda_c_fused_ib == 0:
            return losses

        z1 = aux_data.get("Z1")
        z2 = aux_data.get("Z2")
        z = aux_data.get("Z")

        if self.lambda_a_ib > 0:
            loss_h_z1 = self.loss_entropy(z1) if z1 is not None else 0.0
            loss_h_z2 = self.loss_entropy(z2) if z2 is not None else 0.0
            losses["a_IB"] = loss_h_z1 + loss_h_z2

        if self.lambda_mi_z1_z2 > 0:
            losses["b_MI_Z1Z2"] = self.loss_mi_z1_z2(z1, z2)

        if self.lambda_c_fused_ib > 0:
            losses["c_FusedIB"] = self.loss_club_z_z1(z, z1.detach()) + self.loss_club_z_z2(z, z2.detach())

        return losses