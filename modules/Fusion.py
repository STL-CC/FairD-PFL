# ==============================================================================
# FILE: modules/Fusion.py
# DESC: Feature fusion modules for FairD-PFL.
# ==============================================================================
import torch
import torch.nn as nn

class Fusion_MLP(nn.Module):
    """Concatenate -> 2-layer MLP -> fused representation."""
    def __init__(self, in_features_z1, in_features_z2, hidden_dim=512, out_dim=256, dropout=0.5):
        super().__init__()
        in_features = in_features_z1 + in_features_z2
        self.out_features = out_dim
        
        self.fusion_net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )
    
    def forward(self, z1, z2):
        z_concat = torch.cat([z1, z2], dim=1)
        z_fused = self.fusion_net(z_concat)
        return z_fused