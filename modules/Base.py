# ==============================================================================
# FILE: modules/Base.py
# DESC: Small reusable building blocks for model components.
# ==============================================================================
import torch.nn as nn


class Flatten(nn.Module):
    """Flatten a tensor to (B, -1) while keeping the batch dimension."""

    def forward(self, x):
        return x.view(x.size(0), -1)