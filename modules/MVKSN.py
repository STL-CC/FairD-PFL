# ==============================================================================
# FILE: modules/MVKSN.py
# DESC: MVKSN encoder (H1-MLP + H2-Transformer) for each view.
# ==============================================================================
import torch
import torch.nn as nn


class H1_MLP_Encoder(nn.Module):
    """Learn edge features from the flattened partial-correlation vector."""

    def __init__(self, in_features_m, hidden_dim, out_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features_m, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x_flat_edges):
        return self.net(x_flat_edges)


class H2_TopoTransformer(nn.Module):
    """Learn higher-order features from triangle-based sequences."""

    def __init__(self, in_dim, model_dim, num_heads, num_layers, dropout):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation='relu',
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))

    def forward(self, x_h2_feat):
        batch_size, _ = x_h2_feat.shape
        x_seq = x_h2_feat.view(batch_size, -1, 2)
        x = self.input_proj(x_seq)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.transformer(x)
        return x[:, 0]


class MVKSN(nn.Module):
    """MVKSN encoder for one view (H1 + H2 branches)."""

    def __init__(self, args, num_rois, use_h1=True, use_h2=True):
        super().__init__()
        self.num_rois = num_rois
        self.args = args
        self.use_h1 = bool(use_h1)
        self.use_h2 = bool(use_h2)
        self.out_features = 0

        if self.use_h1:
            if num_rois <= 1:
                print(f"Warning: Cannot create H1 branch for num_rois={num_rois}. Skipping.")
                self.use_h1 = False
            else:
                num_edges_m = num_rois * (num_rois - 1) // 2
                self.h1_branch = H1_MLP_Encoder(
                    in_features_m=num_edges_m,
                    hidden_dim=args.h1_mlp_hidden_dim,
                    out_dim=args.h1_mlp_out_dim,
                    dropout=args.h1_mlp_dropout,
                )
                self.out_features += args.h1_mlp_out_dim

        if self.use_h2:
            self.h2_branch = H2_TopoTransformer(
                in_dim=2,
                model_dim=args.h2_t_dim,
                num_heads=args.h2_t_heads,
                num_layers=args.h2_t_depth,
                dropout=args.h2_t_dropout,
            )
            self.out_features += args.h2_t_dim

        if self.out_features == 0 and (self.use_h1 or self.use_h2):
            print(f"Warning: MVKSN encoder (N={num_rois}) enabled but output dim is 0.")
        elif not self.use_h1 and not self.use_h2:
            print("Info: MVKSN encoder has both branches disabled; it will return zeros.")

    def forward(self, fc_partial, h2_feat):
        features = []
        if self.use_h1:
            if fc_partial is None:
                raise ValueError("H1 branch is enabled but fc_partial is None.")
            features.append(self.h1_branch(fc_partial))
        if self.use_h2:
            if h2_feat is None:
                raise ValueError("H2 branch is enabled but h2_feat is None.")
            features.append(self.h2_branch(h2_feat))

        if not features:
            batch_size = fc_partial.shape[0] if fc_partial is not None else h2_feat.shape[0]
            device_tensor = fc_partial if fc_partial is not None else h2_feat
            return torch.zeros((batch_size, 0), device=device_tensor.device, dtype=device_tensor.dtype)

        return torch.cat(features, dim=1)