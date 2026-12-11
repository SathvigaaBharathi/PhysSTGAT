"""
===================================================================================
Baseline Comparison Suite for Phys-STGAT Hydrogeological Modeling
===================================================================================
This module provides five standardized benchmark architectures for groundwater
depth prediction, designed to evaluate against Phys-STGAT under identical data
splits and metrics without physics regularization:

1. RandomForestBaseline:
   - Non-spatial, non-temporal tabular regressor (Random Forest / XGBoost).
   - Treats node-day observations independently.
2. VanillaRNNBaseline:
   - 2-layer Recurrent Neural Network (nn.RNN).
   - Evaluates node-level temporal sequences independently without spatial topology.
3. LSTMBaseline:
   - 2-layer Long Short-Term Memory Network (nn.LSTM).
   - Captures multi-day temporal lag, but ignores spatial connectivity.
4. IsotropicGCNGRU:
   - Graph Convolutional Network (GCNConv) coupled with GRU temporal units.
   - Operates on an unweighted/isotropic adjacency matrix (ignoring terrain gradient).
   - Highly optimized with vectorized spatio-temporal graph batching.
5. ConvLSTMBaseline:
   - 2D Spatio-Temporal Convolutional LSTM.
   - Treats raster patches as flat 2D Euclidean images, ignoring directional topography.
===================================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from torch_geometric.nn import GCNConv
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False


# =============================================================================
# 1. Random Forest / XGBoost Tabular Baseline (Non-Spatial, Non-Temporal)
# =============================================================================
class RandomForestBaseline:
    """
    Non-Spatial, Non-Temporal Point Baseline.
    Flattens spatial and temporal dimensions into tabular features per node-day.
    Ignores spatial topology, graph connectivity, and sequential time dependencies.
    """
    def __init__(self, n_estimators: int = 150, max_depth: int = 10, use_xgboost: bool = False, random_state: int = 42):
        self.use_xgboost = use_xgboost and XGBOOST_AVAILABLE
        self.random_state = random_state
        if self.use_xgboost:
            self.model = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.05,
                random_state=random_state,
                n_jobs=-1
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1
            )

    def fit(self, X_tab: np.ndarray, y_tab: np.ndarray):
        """
        X_tab: [N_samples, Features]
        y_tab: [N_samples]
        """
        self.model.fit(X_tab, y_tab)
        return self

    def predict(self, X_tab: np.ndarray) -> np.ndarray:
        return self.model.predict(X_tab)


# =============================================================================
# 2. Vanilla Recurrent Neural Network (Vanilla RNN)
# =============================================================================
class VanillaRNNBaseline(nn.Module):
    """
    Vanilla Recurrent Neural Network (2-layer nn.RNN).
    Evaluates node-level time series independently across T=29 days.
    Ignores spatial graph connections, neighbor influences, and physics regularization.
    """
    def __init__(self, in_features: int = 13, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super(VanillaRNNBaseline, self).__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.rnn = nn.RNN(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            nonlinearity='tanh',
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [Batch, T, in_features]
        Returns: [Batch, T, 1]
        """
        rnn_out, _ = self.rnn(x)  # [Batch, T, hidden_dim]
        out = self.head(rnn_out)   # [Batch, T, 1]
        return out


# =============================================================================
# 3. Standard Long Short-Term Memory Network (Standard LSTM)
# =============================================================================
class LSTMBaseline(nn.Module):
    """
    Standard Long Short-Term Memory Network (2-layer nn.LSTM).
    Captures multi-day temporal dependencies and memory gating, but operates on
    isolated well nodes without spatial message-passing or physics loss constraints.
    """
    def __init__(self, in_features: int = 13, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super(LSTMBaseline, self).__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [Batch, T, in_features]
        Returns: [Batch, T, 1]
        """
        lstm_out, _ = self.lstm(x)  # [Batch, T, hidden_dim]
        out = self.head(lstm_out)   # [Batch, T, 1]
        return out


# =============================================================================
# 4. Standard Graph Convolutional Network + GRU (Isotropic GCN + GRU)
# =============================================================================
class IsotropicGCNGRU(nn.Module):
    """
    Standard Graph Convolutional Network + GRU.
    Combines PyTorch Geometric isotropic GCN layers (GCNConv) with GRU temporal layers.
    CRITICAL DISTINCTION: Uses an UNWEIGHTED/ISOTROPIC adjacency matrix, treating
    all 8-neighbor edges equally and ignoring terrain elevation gradients (Δz/Δd).
    Optimized with vectorized spatio-temporal batching for millisecond execution.
    """
    def __init__(self, in_features: int = 13, hidden_dim: int = 64, out_dim: int = 1):
        super(IsotropicGCNGRU, self).__init__()
        if not PYG_AVAILABLE:
            raise ImportError("PyTorch Geometric is required for IsotropicGCNGRU.")

        self.gru = nn.GRU(input_size=in_features, hidden_size=hidden_dim, batch_first=True)
        # 2-layer isotropic GCN without edge attribute conditioning
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(32, out_dim)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        x: [N_patch, T, in_features]
        edge_index: [2, E] Unweighted / isotropic edge indices
        Returns: [N_patch, T, 1]
        """
        gru_out, _ = self.gru(x)  # [N_patch, T, hidden_dim]
        N, T, H = gru_out.shape

        if edge_index.numel() == 0:
            return self.head(gru_out)

        # Spatio-temporal batching: construct multi-temporal disjoint graphs in 1 step
        # Repeat edge_index for all T timesteps with offset t*N
        E = edge_index.size(1)
        offsets = (torch.arange(T, device=x.device) * N).view(T, 1, 1)  # [T, 1, 1]
        eidx_expanded = edge_index.unsqueeze(0).expand(T, -1, -1) + offsets  # [T, 2, E]
        eidx_batched = eidx_expanded.permute(1, 0, 2).reshape(2, T * E)  # [2, T*E]

        # Flatten features along time: [T, N, H] -> [T*N, H]
        h_flat = gru_out.permute(1, 0, 2).reshape(T * N, H)

        # Single batched isotropic GCN execution
        h1 = F.relu(self.gcn1(h_flat, eidx_batched))
        h2 = self.gcn2(h1, eidx_batched)
        h_spatial = h2 + h_flat  # Residual connection

        # Unpack back to [N, T, H]
        h_spatial = h_spatial.view(T, N, H).permute(1, 0, 2)
        out = self.head(h_spatial)  # [N, T, 1]
        return out


# =============================================================================
# 5. ConvLSTM (2D Spatio-Temporal Convolutional LSTM)
# =============================================================================
class ConvLSTMCell(nn.Module):
    """
    Basic 2D Convolutional LSTM cell for spatial grid sequences.
    """
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super(ConvLSTMCell, self).__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor):
        combined = torch.cat([x, h_prev], dim=1)
        conv_output = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.chunk(conv_output, 4, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTMBaseline(nn.Module):
    """
    2D Spatio-Temporal Convolutional LSTM.
    Treats the 2D raster patches over T=29 days as regular Euclidean image tensors.
    Captures local 2D grid convolutions, but assumes terrain is a flat image matrix,
    ignoring anisotropic hydraulic flow paths, gravity slopes, and physics constraints.
    """
    def __init__(self, in_channels: int = 13, hidden_channels: int = 32, kernel_size: int = 3):
        super(ConvLSTMBaseline, self).__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.cell1 = ConvLSTMCell(in_channels, hidden_channels, kernel_size)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, 16, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        x_seq: [Batch, T, C_in, H, W]
        Returns: [Batch, T, 1, H, W]
        """
        B, T, C, H, W = x_seq.shape
        device = x_seq.device

        h1 = torch.zeros(B, self.hidden_channels, H, W, device=device)
        c1 = torch.zeros(B, self.hidden_channels, H, W, device=device)

        outputs = []
        for t in range(T):
            xt = x_seq[:, t, :, :, :]  # [B, C, H, W]
            h1, c1 = self.cell1(xt, h1, c1)
            out_t = self.head(h1)      # [B, 1, H, W]
            outputs.append(out_t)

        return torch.stack(outputs, dim=1)  # [B, T, 1, H, W]
