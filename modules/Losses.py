# ==============================================================================
# FILE: modules/Losses.py
# DESC: Information-theoretic loss estimators used by FairD-PFL.
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==============================================================================
# 1.a: Rényi entropy estimator (for H(Z1) + H(Z2))
# ==============================================================================
class RenyisEntropyEstimator(nn.Module):
    """Rényi entropy estimator for H(Z), used for IB regularization."""
    def __init__(self, alpha=1.01, sigma=5.0):
        super().__init__()
        self.alpha = alpha
        self.sigma = sigma
        self.log_alpha = math.log(alpha)

    def _kernel_matrix(self, z):
        """Compute Gaussian kernel matrix K_ij."""
        # z: (B, D)
        B, D = z.shape
        z_expanded = z.unsqueeze(1) # (B, 1, D)
        z_expanded_t = z.unsqueeze(0) # (1, B, D)
        
        # (B, B, D)
        diff = z_expanded - z_expanded_t
        # (B, B)
        norm_sq = torch.sum(diff * diff, dim=2)
        
        # Gaussian kernel
        sigma_sq = self.sigma * self.sigma
        kernel = torch.exp(-norm_sq / (2 * sigma_sq))
        return kernel

    def forward(self, z):
        """Estimate H(Z) = -E[log p(z)] (non-parametric)."""
        # z: (B, D)
        if z is None or z.shape[0] < 2:
            return torch.tensor(0.0, device=z.device if z is not None else torch.device('cpu'))
            
        B = z.shape[0]
        K = self._kernel_matrix(z)
        
        # p(z) = 1/B * sum(K(z, z_j))
        
        p_z = K.mean(dim=1) # (B,)
        # Avoid log(0)
        p_z = p_z.clamp(min=1e-8)
        
        # H(Z) = -E[log(p(z))]
        entropy = -torch.mean(torch.log(p_z))
        
        # Return H(Z) directly for minimization.
        return entropy

# ==============================================================================
# 1.b: CLUB estimator (upper bound for I(Z1; Z2))
# ==============================================================================
class CLUBEstimator(nn.Module):
    """CLUB estimator for the upper bound of I(Z1; Z2)."""
    def __init__(self, z1_dim, z2_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = (z1_dim + z2_dim) // 2
        
        # q(z1 | z2)
        self.q_z1_given_z2 = nn.Sequential(
            nn.Linear(z1_dim + z2_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            # Output Gaussian parameters (mu, log_sigma)
            nn.Linear(hidden_dim, z1_dim * 2) 
        )
        self.z1_dim = z1_dim

    def _get_gaussian_params(self, z1, z2):
        # (B, D1+D2)
        x = torch.cat([z1, z2], dim=1)
        params = self.q_z1_given_z2(x)
        # (B, D1), (B, D1)
        mu, log_sigma = params[:, :self.z1_dim], params[:, self.z1_dim:]
        log_sigma = torch.clamp(log_sigma, -10.0, 2.0)  # Stabilize training
        return mu, log_sigma

    def _log_prob(self, z1, mu, log_sigma):
        """Compute log q(z1 | z2)."""
        # z1: (B, D1)
        # mu, log_sigma: (B, D1)
        sigma = torch.exp(log_sigma)
        
        # (B, D1)
        log_p = -0.5 * ((z1 - mu) / (sigma + 1e-8))**2 - log_sigma - 0.5 * math.log(2 * math.pi)
        
        # (B,)
        return torch.sum(log_p, dim=1)

    def forward(self, z1, z2):
        """Estimate I_CLUB(Z1; Z2) upper bound for minimization."""
        mu, log_sigma = self._get_gaussian_params(z1, z2)
        
        # E[log q(z1|z2)] (B,)
        log_q_z1_given_z2 = self._log_prob(z1, mu, log_sigma)
        
        # E[log q(z1_perm|z2)]
        # z1_perm: (B, D1)
        z1_perm = z1[torch.randperm(z1.shape[0]), :]
        log_q_z1_perm_given_z2 = self._log_prob(z1_perm, mu, log_sigma)
        
        # (B,) -> scalar
        # I(Z1; Z2) \approx E[log q(z1|z2)] - E[log q(z1_perm|z2)]
        mi_upper_bound = torch.mean(log_q_z1_given_z2) - torch.mean(log_q_z1_perm_given_z2)
        
        # We minimize this value, so it should not be negative.
        return mi_upper_bound.clamp(min=0.0)

# ==============================================================================
# NOTE: MINE estimator has been removed. Use CLUB instead.
# ==============================================================================