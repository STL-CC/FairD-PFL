# ==============================================================================
# FILE: modules/Classifier.py
# DESC: Classification heads for FairD-PFL.
# ==============================================================================
import torch.nn as nn

class Classifier_MLP(nn.Module):
    """A simple 3-layer MLP classifier head."""
    def __init__(self, in_features, hidden_features=256, out_features=2, dropout=0.5):
        super().__init__()
        self.head = nn.Sequential(
            # Layer 1
            nn.Linear(in_features, hidden_features),
            nn.LayerNorm(hidden_features),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            # Layer 2
            nn.Linear(hidden_features, hidden_features // 2),
            nn.LayerNorm(hidden_features // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            # Output Layer
            nn.Linear(hidden_features // 2, out_features)
        )
    
    def forward(self, x):
        return self.head(x)