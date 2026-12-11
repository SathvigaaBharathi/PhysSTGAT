"""
===================================================================================
Ablation Study Model Architectures & Decoupled Loss Modules for Phys-STGAT
===================================================================================
Provides strictly decoupled model variants and configurable loss functions:

1. PhysicsAnisotropicMultiHeadGAT:
   - 8-Head GAT layer conditioned on terrain slope: [h_i, h_j, dz, slope].
2. StandardIsotropicMultiHeadGAT:
   - Standard 8-Head GAT without edge attributes: [h_i, h_j].
3. PhysSTGAT_Model:
   - Modular backbone supporting both anisotropic and isotropic GAT with vectorized
     temporal batching for millisecond execution.
4. StrictlyDecoupledPhysicsLoss:
   - Loss function with explicit, independent float weights:
     (lambda_well, lambda_mass, lambda_richards, lambda_smooth).
===================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing

# =============================================================================
# 1. Anisotropic 8-Head GAT (Terrain Gradient / Slope Conditioned)
# =============================================================================
class PhysicsAnisotropicMultiHeadGAT(MessagePassing):
    """
    Anisotropic 8-Head Graph Attention Layer with edge slope attributes (dz, slope).
    """
    def __init__(self, in_channels: int, out_channels: int, heads: int = 8):
        super(PhysicsAnisotropicMultiHeadGAT, self).__init__(aggr='add')
        self.heads = heads
        self.out_channels = out_channels
        self.head_dim = out_channels // heads
        assert out_channels % heads == 0, "out_channels must be divisible by heads"

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        # Evaluates: [h_i_head, h_j_head, dz, slope]
        self.att = nn.Linear(2 * self.head_dim + 2, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        h = self.lin(x)
        return self.propagate(edge_index, h=h, edge_attr=edge_attr)

    def message(self, h_i: torch.Tensor, h_j: torch.Tensor, edge_attr: torch.Tensor):
        E = h_i.size(0)
        h_i_heads = h_i.view(E, self.heads, self.head_dim)
        h_j_heads = h_j.view(E, self.heads, self.head_dim)
        edge_attr_exp = edge_attr.unsqueeze(1).expand(-1, self.heads, -1)  # [E, heads, 2]

        cat_feat = torch.cat([h_i_heads, h_j_heads, edge_attr_exp], dim=-1)
        alpha = F.leaky_relu(self.att(cat_feat))
        alpha = torch.softmax(alpha, dim=0)
        out = h_j_heads * alpha
        return out.view(E, self.out_channels)


# =============================================================================
# 2. Standard Isotropic 8-Head GAT (Self-Attention Without Edge Slope Attributes)
# =============================================================================
class StandardIsotropicMultiHeadGAT(MessagePassing):
    """
    Standard Isotropic 8-Head Graph Attention Layer (Veličković et al. 2018).
    Treats all graph connections uniformly based solely on node features [h_i, h_j],
    ignoring terrain slope and gravitational drainage directionality.
    """
    def __init__(self, in_channels: int, out_channels: int, heads: int = 8):
        super(StandardIsotropicMultiHeadGAT, self).__init__(aggr='add')
        self.heads = heads
        self.out_channels = out_channels
        self.head_dim = out_channels // heads
        assert out_channels % heads == 0, "out_channels must be divisible by heads"

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        # Evaluates: [h_i_head, h_j_head]
        self.att = nn.Linear(2 * self.head_dim, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        h = self.lin(x)
        return self.propagate(edge_index, h=h)

    def message(self, h_i: torch.Tensor, h_j: torch.Tensor):
        E = h_i.size(0)
        h_i_heads = h_i.view(E, self.heads, self.head_dim)
        h_j_heads = h_j.view(E, self.heads, self.head_dim)

        cat_feat = torch.cat([h_i_heads, h_j_heads], dim=-1)
        alpha = F.leaky_relu(self.att(cat_feat))
        alpha = torch.softmax(alpha, dim=0)
        out = h_j_heads * alpha
        return out.view(E, self.out_channels)


# =============================================================================
# 3. Unified Phys-STGAT Model (Modular Backbone with Vectorized Execution)
# =============================================================================
class PhysSTGAT_Model(nn.Module):
    """
    Unified Spatio-Temporal Graph Attention Network.
    Accepts is_anisotropic flag to switch between terrain-conditioned and isotropic attention.
    Optimized with vectorized spatio-temporal graph batching.
    """
    def __init__(self, in_features: int = 13, hidden_dim: int = 64, out_dim: int = 1, heads: int = 8, is_anisotropic: bool = True):
        super(PhysSTGAT_Model, self).__init__()
        self.is_anisotropic = is_anisotropic
        self.gru = nn.GRU(input_size=in_features, hidden_size=hidden_dim, batch_first=True)

        if is_anisotropic:
            self.spatial_gat = PhysicsAnisotropicMultiHeadGAT(hidden_dim, hidden_dim, heads=heads)
        else:
            self.spatial_gat = StandardIsotropicMultiHeadGAT(hidden_dim, hidden_dim, heads=heads)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(32, out_dim)
        )

    def forward(self, data, timestep=None):
        x, edge_index, edge_attr = data.x, data.edge_index, getattr(data, 'edge_attr', None)
        gru_out, _ = self.gru(x)  # [N, T, hidden_dim]
        N, T, H = gru_out.shape

        if timestep is not None:
            h_t = gru_out[:, timestep, :]
            if edge_index.numel() > 0:
                if self.is_anisotropic and edge_attr is not None:
                    h_spatial = self.spatial_gat(h_t, edge_index, edge_attr)
                else:
                    h_spatial = self.spatial_gat(h_t, edge_index)
            else:
                h_spatial = h_t
            return self.head(h_spatial)

        # Vectorized multi-temporal execution in ONE single GAT call
        if edge_index.numel() == 0:
            return self.head(gru_out)

        E = edge_index.size(1)
        offsets = (torch.arange(T, device=x.device) * N).view(T, 1, 1)
        eidx_batched = (edge_index.unsqueeze(0).expand(T, -1, -1) + offsets).permute(1, 0, 2).reshape(2, T * E)
        h_flat = gru_out.permute(1, 0, 2).reshape(T * N, H)

        if self.is_anisotropic and edge_attr is not None:
            eattr_batched = edge_attr.unsqueeze(0).expand(T, -1, -1).reshape(T * E, -1)
            h_sp = self.spatial_gat(h_flat, eidx_batched, eattr_batched)
        else:
            h_sp = self.spatial_gat(h_flat, eidx_batched)

        h_sp = h_sp.view(T, N, H).permute(1, 0, 2)
        return self.head(h_sp)


# =============================================================================
# 4. Strictly Decoupled Configurable Physics Loss Module
# =============================================================================
class StrictlyDecoupledPhysicsLoss(nn.Module):
    """
    Configurable Loss with strictly decoupled individual weights:
    - lambda_well: Data loss weight at monitored wells (default: 1.0)
    - lambda_mass: Surface mass-balance loss weight (default: 0.1)
    - lambda_richards: Vertical unsaturated gravity-driven Richards flow weight (default: 0.1)
    - lambda_smooth: 2nd-order temporal continuity penalty weight (default: 0.01)
    """
    def __init__(self, lambda_well: float = 1.0, lambda_mass: float = 0.1, lambda_richards: float = 0.1, lambda_smooth: float = 0.01):
        super(StrictlyDecoupledPhysicsLoss, self).__init__()
        self.lambda_well = float(lambda_well)
        self.lambda_mass = float(lambda_mass)
        self.lambda_richards = float(lambda_richards)
        self.lambda_smooth = float(lambda_smooth)

    def forward(self, y_seq_pred: torch.Tensor, yT_true_scaled: torch.Tensor, mask: torch.Tensor,
                edge_index: torch.Tensor, edge_attr: torch.Tensor,
                node_z: torch.Tensor, node_ks: torch.Tensor, node_sy: torch.Tensor, node_phi_cum: torch.Tensor):

        device = y_seq_pred.device
        Y_STD, Y_MEAN = 2.14, 6.95

        # 1. Supervised Well Data Loss (evaluates MSE on target station at final day)
        well_mask = (mask > 0.5).squeeze(-1)
        if well_mask.sum() > 0 and self.lambda_well > 0.0:
            yT_pred = y_seq_pred[:, -1, 0]
            loss_data = F.mse_loss(yT_pred[well_mask], yT_true_scaled[well_mask, 0])
        else:
            loss_data = torch.tensor(0.0, device=device)

        # Unscale predictions to physical meters across patch
        y0_m = (y_seq_pred[:, 0, 0:1] * Y_STD) + Y_MEAN
        yT_m = (y_seq_pred[:, -1, 0:1] * Y_STD) + Y_MEAN
        dh_pred = y0_m - yT_m  # Water table rise in meters

        # 2. Surface Water-Balance Mass Loss (L_mass) across all patch nodes
        # Enforces cumulative head rise consistent with net rainfall recharge: dh = Phi / Sy
        if self.lambda_mass > 0.0:
            expected_dh = node_phi_cum / (node_sy + 1e-5)
            loss_mass = F.mse_loss(dh_pred, expected_dh)
        else:
            loss_mass = torch.tensor(0.0, device=device)

        # 3. Richards Vertical Vadose Flow & Lateral Head Loss (L_Richards)
        # Vertical: percolation rate dh/T cannot exceed soil hydraulic conductivity Ks
        # Lateral: water cannot flow against topography-induced hydraulic head
        if self.lambda_richards > 0.0:
            v_infil = torch.relu(dh_pred) / 29.0
            loss_richards_vert = torch.mean(torch.relu(v_infil - node_ks)) * 50.0 + torch.mean(torch.relu(-dh_pred)) * 0.5
            if edge_index.numel() > 0 and edge_attr is not None:
                src, dst = edge_index[0], edge_index[1]
                slope = edge_attr[:, 1]
                H = node_z - yT_m
                dH = H[src, 0] - H[dst, 0]
                loss_richards_lat = torch.mean(torch.relu(-dH * slope)) * 5.0
            else:
                loss_richards_lat = torch.tensor(0.0, device=device)
            loss_richards = loss_richards_vert + loss_richards_lat
        else:
            loss_richards = torch.tensor(0.0, device=device)

        # 4. Temporal Smoothness Loss (L_smooth) across all patch timesteps
        # Penalizes high-frequency day-to-day acceleration / second differences
        if self.lambda_smooth > 0.0:
            dy1 = y_seq_pred[:, 1:, 0] - y_seq_pred[:, :-1, 0]
            dy2 = dy1[:, 1:] - dy1[:, :-1]
            loss_smooth = torch.mean(dy2 ** 2) * 50.0
        else:
            loss_smooth = torch.tensor(0.0, device=device)

        # Explicit Weighted Decoupled Combination
        total_loss = (self.lambda_well * loss_data) + \
                     (self.lambda_mass * loss_mass) + \
                     (self.lambda_richards * loss_richards) + \
                     (self.lambda_smooth * loss_smooth)

        return total_loss, loss_data, loss_mass, loss_richards, loss_smooth
