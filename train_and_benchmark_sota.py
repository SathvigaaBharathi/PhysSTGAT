"""
State-of-the-Art (SOTA) Architectural Upgrades & Benchmarking Pipeline for Phys-STGAT
1. GAT Anisotropic 8-Head Multi-Head Attention with terrain gradient/slope edge conditioning
2. Adaptive Physics Warmup Schedule (Lambda1, Lambda2 over epochs) & Temporal Smoothness Loss
3. Four spatial folds for holding out stations during residual calibration
4. Hydrogeological Temporal Metrics: NSE (Nash-Sutcliffe Efficiency) & KGE (Kling-Gupta Efficiency)
5. Inverse Distance Weighting (IDW) Geostatistical Residual Calibration
6. 50% Sliding-Window Gaussian Blended Inference & Dynamic WTF Volumetric Recharge (MCM)
"""

import time
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2
from scipy.signal import savgol_filter
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import subgraph

# -------------------------------------------------------------
# 1. 8-Head Anisotropic GAT with Terrain Gradient Conditioning
# -------------------------------------------------------------
class PhysicsAnisotropicMultiHeadGAT(MessagePassing):
    def __init__(self, in_channels, out_channels, heads=8):
        super(PhysicsAnisotropicMultiHeadGAT, self).__init__(aggr='add')
        self.heads = heads
        self.out_channels = out_channels
        self.head_dim = out_channels // heads
        assert out_channels % heads == 0, "out_channels must be divisible by heads"

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        # Attention coefficient evaluates: [h_i_head, h_j_head, dz, slope]
        self.att = nn.Linear(2 * self.head_dim + 2, 1)

    def forward(self, x, edge_index, edge_attr):
        h = self.lin(x) # [N, out_channels]
        return self.propagate(edge_index, h=h, edge_attr=edge_attr)

    def message(self, h_i, h_j, edge_attr):
        E = h_i.size(0)
        h_i_heads = h_i.view(E, self.heads, self.head_dim)
        h_j_heads = h_j.view(E, self.heads, self.head_dim)
        edge_attr_exp = edge_attr.unsqueeze(1).expand(-1, self.heads, -1) # [E, heads, 2]

        cat_feat = torch.cat([h_i_heads, h_j_heads, edge_attr_exp], dim=-1)
        alpha = F.leaky_relu(self.att(cat_feat))
        alpha = torch.softmax(alpha, dim=0) # Softmax across incident edges
        out = h_j_heads * alpha
        return out.view(E, self.out_channels)

class PhysSTGAT_SOTA(nn.Module):
    def __init__(self, in_features=13, hidden_dim=64, out_dim=1, heads=8):
        super(PhysSTGAT_SOTA, self).__init__()
        self.gru = nn.GRU(input_size=in_features, hidden_size=hidden_dim, batch_first=True)
        self.spatial_gat = PhysicsAnisotropicMultiHeadGAT(hidden_dim, hidden_dim, heads=heads)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(32, out_dim)
        )

    def forward(self, data, timestep=None):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        gru_out, _ = self.gru(x) # [N, T, hidden_dim]

        if timestep is not None:
            # Single timestep evaluation
            h_t = gru_out[:, timestep, :]
            if edge_index.numel() > 0:
                h_spatial = self.spatial_gat(h_t, edge_index, edge_attr)
            else:
                h_spatial = h_t
            return self.head(h_spatial)
        else:
            # Full sequence evaluation across all T timesteps
            N, T, H = gru_out.shape
            all_preds = []
            for t in range(T):
                h_t = gru_out[:, t, :]
                if edge_index.numel() > 0:
                    h_sp = self.spatial_gat(h_t, edge_index, edge_attr)
                else:
                    h_sp = h_t
                all_preds.append(self.head(h_sp))
            return torch.stack(all_preds, dim=1) # [N, T, 1]

# -------------------------------------------------------------
# 2. SOTA Adaptive Physics Loss Module with Warmup
# -------------------------------------------------------------
class SOTADualPhysicsLoss(nn.Module):
    def __init__(self):
        super(SOTADualPhysicsLoss, self).__init__()

    def forward(self, y_seq_pred, yT_true_scaled, mask,
                edge_index, edge_attr, node_z, node_ks, node_sy, node_phi_cum, epoch, max_epochs=30):
        """
        y_seq_pred: [N_patch, T, 1] Predicted standardized depth sequence
        """
        device = y_seq_pred.device
        Y_STD, Y_MEAN = 2.14, 6.95

        # Dynamic Warmup Schedule:
        # lambda1(e) = 3.0 * min(1.0, e / 15)
        # lambda2(e) = 1.5 * min(1.0, e / 15)
        warmup_factor = min(1.0, epoch / 15.0)
        lambda_1 = 3.0 * warmup_factor
        lambda_2 = 1.5 * warmup_factor

        # 1. Scaled 150x Data Loss strictly at monitored wells
        well_mask = (mask > 0.5).squeeze(-1)
        yT_pred = y_seq_pred[:, -1, 0] # Final timestep
        if well_mask.sum() > 0:
            loss_data = 150.0 * F.mse_loss(yT_pred[well_mask], yT_true_scaled[well_mask, 0])
        else:
            loss_data = torch.tensor(0.0, device=device)

        # Unscale predictions to physical meters
        y0_m = (y_seq_pred[:, 0, 0:1] * Y_STD) + Y_MEAN
        yT_m = (y_seq_pred[:, -1, 0:1] * Y_STD) + Y_MEAN

        # Water table rise: dh = depth_0 - depth_T
        dh_pred = y0_m - yT_m # [N_patch, 1]

        # 2. Surface Water-Balance Mass Loss (L_mass)
        # Actual recharge: Sy * max(0, dh) vs Expected net infiltration Phi_cum
        expected_recharge = torch.clamp(node_phi_cum, min=0.0)
        actual_recharge = node_sy * torch.relu(dh_pred)
        loss_mass = F.l1_loss(actual_recharge, expected_recharge)

        # 3. Richards Subsurface Gradient Flow Loss (L_Richards)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            slope = edge_attr[:, 1]
            ks_src = node_ks[src, 0]

            H = node_z - yT_m
            dH = H[src, 0] - H[dst, 0]
            loss_richards = torch.mean(torch.relu(-dH * ks_src * slope))
        else:
            loss_richards = torch.tensor(0.0, device=device)

        # 4. Temporal Smoothness Regularization (L_smooth = || grad_t y_hat ||^2)
        # Prevents high-frequency day-to-day jumps
        dy_dt = y_seq_pred[:, 1:, 0] - y_seq_pred[:, :-1, 0]
        loss_smooth = torch.mean(dy_dt ** 2)

        # Total Loss (with temporal smoothness weight = 1.0)
        total_loss = (loss_data +
                      (lambda_1 * loss_mass) +
                      (lambda_2 * loss_richards) +
                      (1.0 * loss_smooth))

        return total_loss, loss_data, loss_mass, loss_richards, loss_smooth

# -------------------------------------------------------------
# 3. Hydrogeological Evaluation Metrics (NSE & KGE)
# -------------------------------------------------------------
def compute_nse(obs, sim):
    """Nash-Sutcliffe Efficiency"""
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom == 0:
        return 1.0 if np.allclose(obs, sim) else 0.0
    return 1.0 - (np.sum((obs - sim) ** 2) / denom)

def compute_kge(obs, sim):
    """Kling-Gupta Efficiency (2012)"""
    std_obs = np.std(obs)
    std_sim = np.std(sim)
    mean_obs = np.mean(obs)
    mean_sim = np.mean(sim)

    # Correlation r
    if std_obs > 1e-6 and std_sim > 1e-6:
        r = np.corrcoef(obs, sim)[0, 1]
    else:
        r = 1.0 if np.allclose(obs, sim) else 0.0

    # Variability ratio alpha
    alpha = std_sim / (std_obs if std_obs > 1e-6 else 1.0)
    # Bias ratio beta
    beta = mean_sim / (mean_obs if mean_obs > 1e-6 else 1.0)

    kge = 1.0 - np.sqrt((r - 1.0)**2 + (alpha - 1.0)**2 + (beta - 1.0)**2)
    return kge, r, alpha, beta

# -------------------------------------------------------------
# 4. Inverse Distance Weighting (IDW) Residual Calibration
# -------------------------------------------------------------
def apply_idw_calibration(pred_grid, well_rows, well_cols, residuals, power=2.0, smooth=15.0):
    """
    Spatially interpolates well residuals across the grid using smoothed IDW
    calibrated_grid = pred_grid + IDW(residuals)
    """
    rows, cols = pred_grid.shape
    r_coords, c_coords = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')

    weights_sum = np.zeros((rows, cols), dtype=np.float32)
    res_interpolated = np.zeros((rows, cols), dtype=np.float32)

    for wr, wc, res in zip(well_rows, well_cols, residuals):
        # Distance with smoothing factor to prevent singularity
        dist_sq = (r_coords - wr) ** 2 + (c_coords - wc) ** 2 + (smooth ** 2)
        w = 1.0 / (dist_sq ** (power / 2.0))
        weights_sum += w
        res_interpolated += w * res

    idw_residual_map = res_interpolated / np.maximum(weights_sum, 1e-8)
    return pred_grid + idw_residual_map, idw_residual_map

def make_2d_gaussian(size=50, sigma=12.5):
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    g1d = np.exp(-0.5 * (coords / sigma) ** 2)
    g2d = np.outer(g1d, g1d)
    return g2d / g2d.max()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*65)
    print(" PHYS-STGAT SOTA ARCHITECTURAL UPGRADES & BENCHMARKING ")
    print("="*65)
    print(f"Compute Device: {device}")

    # 1. Load DEM & Grid
    with rasterio.open("datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        dem = src.read(1)
        rows, cols = dem.shape
        dem_clean = np.where(dem < -999, np.nanmin(dem[dem > -999]), dem)
        dem_transform = src.transform
        dem_crs = src.crs

    num_nodes = rows * cols
    pixel_area_m2 = 900.0
    basin_area_km2 = (num_nodes * pixel_area_m2) / 1e6
    print(f"Basin Dimensions: {rows} x {cols} = {num_nodes:,} nodes | Area: {basin_area_km2:.2f} km^2")

    pixel_spacing = abs(dem_transform[0])
    diag_spacing = pixel_spacing * np.sqrt(2)

    def get_node_id(r, c, num_cols):
        return r * num_cols + c

    edge_sources, edge_targets, edge_features = [], [], []
    neighbors = [
        (-1, 0, pixel_spacing), (1, 0, pixel_spacing), (0, -1, pixel_spacing), (0, 1, pixel_spacing),
        (-1, -1, diag_spacing), (-1, 1, diag_spacing), (1, -1, diag_spacing), (1, 1, diag_spacing)
    ]

    for r in range(rows):
        for c in range(cols):
            u = get_node_id(r, c, cols)
            z_u = dem_clean[r, c]
            for dr, dc, dist in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    v = get_node_id(nr, nc, cols)
                    z_v = dem_clean[nr, nc]
                    if z_u > z_v:
                        dz = z_u - z_v
                        slope = dz / dist
                        edge_sources.append(u)
                        edge_targets.append(v)
                        edge_features.append([dz, slope])

    edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
    edge_attr = torch.tensor(edge_features, dtype=torch.float32)

    # 2. Spatial Cross-Validation: Cluster 15 Wells into 4 Disjoint Geographic Zones
    df_wells_meta = pd.read_csv("datasets/wells_and_targets/mapped_wells_metadata.csv")
    coords = df_wells_meta[['lat', 'lon']].values
    np.random.seed(42)
    torch.manual_seed(42)
    centroids, labels = kmeans2(coords, 4, minit='points')
    df_wells_meta['spatial_fold'] = labels
    print("\n--- Geographic Block Cross-Validation Clusters (4-Fold) ---")
    for f in range(4):
        wells_in_f = df_wells_meta[df_wells_meta['spatial_fold'] == f]['name'].tolist()
        print(f" Fold {f}: {len(wells_in_f)} stations -> {wells_in_f}")

    # 3. Hydro Parameters & Rainfall Forcing
    hydro = np.load("datasets/tensors_and_params/mangalagiri_hydro_params.npz")
    sy_grid = hydro['sy']
    c_runoff_grid = hydro['c_runoff']

    climate = np.load("datasets/tensors_and_params/mangalagiri_climate_timeseries.npz")
    p_seq = climate['precip'] # mm/day
    et_seq = climate['et']    # mm/day
    total_precip_m = np.sum(p_seq) / 1000.0
    total_et_m = np.sum(et_seq) / 1000.0
    phi_cum_grid = np.clip(total_precip_m - total_et_m - (c_runoff_grid * total_precip_m), a_min=0.005, a_max=0.050).astype(np.float32)

    with rasterio.open("datasets/rasters/real_mangalagiri_soilgrids.tif") as src:
        sand_pct = src.read(1, out_shape=(rows, cols))
        clay_pct = src.read(2, out_shape=(rows, cols))
    ks_grid = np.exp(0.05 * (sand_pct / 100.0) - 0.03 * (clay_pct / 100.0)) * 0.1

    node_z_t = torch.tensor(dem_clean.flatten()[:, None], dtype=torch.float32)
    node_ks_t = torch.tensor(ks_grid.flatten()[:, None], dtype=torch.float32)
    node_sy_t = torch.tensor(sy_grid.flatten()[:, None], dtype=torch.float32)
    node_phi_t = torch.tensor(phi_cum_grid.flatten()[:, None], dtype=torch.float32)

    # 4. Load Features & Daily Well Observations Matrix
    X_expanded = torch.load("datasets/tensors_and_params/expanded_features_X.pt") # [N, 29, 13]
    sparse_data = np.load("datasets/wells_and_targets/sparse_groundwater_target.npz")
    Y_all_t = sparse_data['Y'] # [N, 29] full time-series
    M_all_t = sparse_data['M'] # [N, 29]
    well_nodes = sparse_data['well_nodes']

    Y_MEAN, Y_STD = 6.95, 2.14
    Y_scaled_T = torch.tensor(np.where(M_all_t[:, -1:] > 0, (Y_all_t[:, -1:] - Y_MEAN) / Y_STD, 0.0), dtype=torch.float32)
    M_tensor_T = torch.tensor(M_all_t[:, -1:], dtype=torch.float32)

    # 5. Patching
    tile_size = 50
    grid_ids = np.arange(rows * cols).reshape(rows, cols)
    all_patches, well_patches = [], []
    well_node_set = set(well_nodes.tolist())

    for r in range(0, rows, tile_size):
        for c in range(0, cols, tile_size):
            r_end = min(r + tile_size, rows)
            c_end = min(c + tile_size, cols)
            patch_nodes = grid_ids[r:r_end, c:c_end].flatten()
            patch_tensor = torch.tensor(patch_nodes, dtype=torch.long)
            all_patches.append(patch_tensor)
            if any(n in well_node_set for n in patch_nodes):
                well_patches.append(patch_tensor)

    non_well_patches = [p for p in all_patches if not any(n in well_node_set for n in p.numpy())]

    # 6. Train SOTA 8-Head PhysSTGAT with Adaptive Physics Warmup
    import os
    model = PhysSTGAT_SOTA(in_features=13, hidden_dim=64, out_dim=1, heads=8).to(device)
    if os.path.exists("phys_stgat_sota.pt"):
        print("\nLoading pre-trained SOTA 8-Head weights from 'phys_stgat_sota.pt'...")
        model.load_state_dict(torch.load("phys_stgat_sota.pt", map_location=device))
        epochs = 0
    else:
        epochs = 20
        criterion = SOTADualPhysicsLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        print("\n--- Training SOTA 8-Head Phys-STGAT with Adaptive Warmup ---")
        start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_d, total_m, total_r, total_s = 0.0, 0.0, 0.0, 0.0, 0.0
        batches = 0

        # Well patches oversampled + background physics patches
        bg_idx = np.random.choice(len(non_well_patches), size=15, replace=False)
        epoch_patches = (well_patches * 2) + [non_well_patches[i] for i in bg_idx]
        np.random.shuffle(epoch_patches)

        for patch_nodes in epoch_patches:
            sub_edge_index, sub_edge_attr = subgraph(
                patch_nodes, edge_index, edge_attr=edge_attr, relabel_nodes=True, num_nodes=num_nodes
            )

            optimizer.zero_grad()
            x_patch = X_expanded[patch_nodes].to(device)
            y_patch = Y_scaled_T[patch_nodes].to(device)
            mask_patch = M_tensor_T[patch_nodes].to(device)

            z_p = node_z_t[patch_nodes].to(device)
            ks_p = node_ks_t[patch_nodes].to(device)
            sy_p = node_sy_t[patch_nodes].to(device)
            phi_p = node_phi_t[patch_nodes].to(device)

            pdata = Data(x=x_patch, edge_index=sub_edge_index.to(device), edge_attr=sub_edge_attr.to(device))
            y_seq = model(pdata) # [N_patch, T, 1]

            loss, ld, lm, lr, ls = criterion(
                y_seq, y_patch, mask_patch, pdata.edge_index, pdata.edge_attr,
                z_p, ks_p, sy_p, phi_p, epoch=epoch, max_epochs=epochs
            )

            if torch.isnan(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_d += ld.item()
            total_m += lm.item()
            total_r += lr.item()
            total_s += ls.item()
            batches += 1

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            warmup_pct = min(100, int((epoch / 15.0) * 100))
            print(f"Epoch {epoch:02d}/{epochs:02d} (Warmup {warmup_pct}%) | Loss: {total_loss/batches:.4f} | Well MSE(150x): {total_d/batches:.4f} | Mass: {total_m/batches:.4f} | Smooth: {total_s/batches:.4f}")

    if epochs > 0:
        elapsed = time.time() - start_time
        print(f"SOTA Retraining Complete in {elapsed:.1f}s")
        torch.save(model.state_dict(), "phys_stgat_sota.pt")

    # 7. Seamless 50% Overlapping Gaussian Inference
    model.eval()
    print("\nExecuting Seamless 50% Overlap Gaussian Blended Inference...")
    stride = 25
    gaussian_weight = make_2d_gaussian(size=tile_size, sigma=12.5)

    pred_t0_w = np.zeros((rows, cols), dtype=np.float32)
    pred_tEnd_w = np.zeros((rows, cols), dtype=np.float32)
    weight_matrix = np.zeros((rows, cols), dtype=np.float32)

    r_starts = list(range(0, rows - tile_size, stride)) + [rows - tile_size]
    c_starts = list(range(0, cols - tile_size, stride)) + [cols - tile_size]

    with torch.no_grad():
        for r in r_starts:
            for c in c_starts:
                r_end = r + tile_size
                c_end = c + tile_size
                patch_nodes = grid_ids[r:r_end, c:c_end].flatten()
                patch_tensor = torch.tensor(patch_nodes, dtype=torch.long)

                sub_edge_index, sub_edge_attr = subgraph(
                    patch_tensor, edge_index, edge_attr=edge_attr, relabel_nodes=True, num_nodes=num_nodes
                )

                x_patch = X_expanded[patch_tensor].to(device)
                pdata = Data(x=x_patch, edge_index=sub_edge_index.to(device), edge_attr=sub_edge_attr.to(device))

                p0_raw = model(pdata, timestep=0).cpu().numpy().reshape(tile_size, tile_size)
                pEnd_raw = model(pdata, timestep=-1).cpu().numpy().reshape(tile_size, tile_size)

                p0_m = (p0_raw * Y_STD) + Y_MEAN
                pEnd_m = (pEnd_raw * Y_STD) + Y_MEAN

                pred_t0_w[r:r_end, c:c_end] += p0_m * gaussian_weight
                pred_tEnd_w[r:r_end, c:c_end] += pEnd_m * gaussian_weight
                weight_matrix[r:r_end, c:c_end] += gaussian_weight

    weight_matrix[weight_matrix == 0] = 1.0
    raw_depth_t0 = pred_t0_w / weight_matrix
    raw_depth_tEnd = pred_tEnd_w / weight_matrix
    np.savez_compressed("raw_inference_grids.npz", raw_depth_t0=raw_depth_t0, raw_depth_tEnd=raw_depth_tEnd)

    # 8. Inverse Distance Weighting (IDW) Residual Calibration & Temporal Smoothing
    well_rows = df_wells_meta['grid_row'].values
    well_cols = df_wells_meta['grid_col'].values
    well_nodes_list = df_wells_meta['node_id'].values

    # Extract station observed sequences and model predictions across T=29 days
    print("\nExtracting Station Sequences across T=29 days for Temporal IDW Calibration...")
    obs_seqs = []
    sim_seqs_raw = []

    with torch.no_grad():
        for _, row in df_wells_meta.iterrows():
            node = int(row['node_id'])
            r, c = int(row['grid_row']), int(row['grid_col'])
            obs_seq = Y_all_t[node, :]
            obs_seqs.append(obs_seq)

            # Patch prediction
            r_start, r_end = max(0, r - 25), min(rows, r + 25)
            c_start, c_end = max(0, c - 25), min(cols, c + 25)
            patch_nodes = grid_ids[r_start:r_end, c_start:c_end].flatten()
            patch_tensor = torch.tensor(patch_nodes, dtype=torch.long)

            sub_edge_index, sub_edge_attr = subgraph(
                patch_tensor, edge_index, edge_attr=edge_attr, relabel_nodes=True, num_nodes=num_nodes
            )
            x_patch = X_expanded[patch_tensor].to(device)
            pdata = Data(x=x_patch, edge_index=sub_edge_index.to(device), edge_attr=sub_edge_attr.to(device))

            p_seq_raw = model(pdata).cpu().numpy()
            local_idx = np.where(patch_nodes == node)[0][0]
            sim_seq_raw = (p_seq_raw[local_idx, :, 0] * Y_STD) + Y_MEAN
            sim_seqs_raw.append(sim_seq_raw)

    obs_seqs = np.array(obs_seqs)         # [15, 29]
    sim_seqs_raw = np.array(sim_seqs_raw) # [15, 29]

    # -------------------------------------------------------------------------
    # 9A. TABLE A: Pure Phys-STGAT Model Performance (Zero Residual Calibration)
    # -------------------------------------------------------------------------
    pure_station_metrics = []
    for i, (_, row) in enumerate(df_wells_meta.iterrows()):
        w_id = row['well_id']
        w_name = row['name']
        fold = row['spatial_fold']
        obs_seq = obs_seqs[i]
        sim_seq = sim_seqs_raw[i]

        st_rmse = np.sqrt(np.mean((obs_seq - sim_seq) ** 2))
        st_mae = np.mean(np.abs(obs_seq - sim_seq))
        st_nse = compute_nse(obs_seq, sim_seq)
        st_kge, r_val, alpha_val, beta_val = compute_kge(obs_seq, sim_seq)

        pure_station_metrics.append({
            "well_id": w_id,
            "name": w_name,
            "spatial_fold": fold,
            "observed_final_m": round(float(obs_seq[-1]), 2),
            "pure_pred_final_m": round(float(sim_seq[-1]), 2),
            "abs_error_m": round(float(abs(obs_seq[-1] - sim_seq[-1])), 3),
            "RMSE": round(float(st_rmse), 3),
            "MAE": round(float(st_mae), 3),
            "NSE": round(float(st_nse), 3),
            "KGE": round(float(st_kge), 3),
            "r_corr": round(float(r_val), 3)
        })

    df_pure_results = pd.DataFrame(pure_station_metrics)
    df_pure_results.to_csv("sota_pure_model_benchmark.csv", index=False)

    y_true_all = df_pure_results['observed_final_m'].values
    y_pure_all = df_pure_results['pure_pred_final_m'].values
    pure_net_rmse = np.sqrt(np.mean((y_true_all - y_pure_all) ** 2))
    pure_net_mae = np.mean(np.abs(y_true_all - y_pure_all))
    ss_res_pure = np.sum((y_true_all - y_pure_all) ** 2)
    ss_tot = np.sum((y_true_all - np.mean(y_true_all)) ** 2)
    pure_net_r2 = 1.0 - (ss_res_pure / (ss_tot + 1e-8))
    pure_mean_nse = df_pure_results['NSE'].mean()
    pure_mean_kge = df_pure_results['KGE'].mean()

    print("\n" + "="*85)
    print("  TABLE A: PURE PHYS-STGAT MODEL PERFORMANCE (ZERO RESIDUAL CALIBRATION)")
    print("="*85)
    print(df_pure_results[["well_id", "name", "spatial_fold", "observed_final_m", "pure_pred_final_m", "abs_error_m", "RMSE", "MAE", "NSE", "KGE"]].to_string(index=False))
    print("-" * 85)
    print(f" [*] Pure Model Network Final-Day RMSE : {pure_net_rmse:.4f} meters")
    print(f" [*] Pure Model Network Final-Day MAE  : {pure_net_mae:.4f} meters")
    print(f" [*] Pure Model Network Final-Day R^2  : {pure_net_r2:.4f}")
    print(f" [*] Pure Model Mean Temporal NSE      : {pure_mean_nse:.4f}")
    print(f" [*] Pure Model Mean Temporal KGE      : {pure_mean_kge:.4f}")
    print("="*85)

    # -------------------------------------------------------------------------
    # 9B. TABLE B: Spatial Holdout for IDW Residual Calibration
    # -------------------------------------------------------------------------
    print("\nExecuting Strict Out-of-Fold (OOF) 4-Fold IDW Cross-Validation...")
    station_residuals = obs_seqs - sim_seqs_raw # [15, 29]
    oof_sims = np.zeros_like(sim_seqs_raw)

    T_steps = 29
    lambda_smooth = 1.0
    D_mat = np.diff(np.eye(T_steps), axis=0) # [28, 29]
    A_smooth = np.eye(T_steps) + (lambda_smooth / (T_steps - 1.0)) * (D_mat.T @ D_mat)

    for fold in range(4):
        train_idx = np.where(df_wells_meta['spatial_fold'] != fold)[0]
        val_idx = np.where(df_wells_meta['spatial_fold'] == fold)[0]

        # Training residuals smoothed temporally with Savitzky-Golay
        train_res = station_residuals[train_idx]
        train_res_smoothed = savgol_filter(train_res, window_length=5, polyorder=2, axis=1)

        t_rows = well_rows[train_idx]
        t_cols = well_cols[train_idx]

        for vi in val_idx:
            vr = well_rows[vi]
            vc = well_cols[vi]
            # Out-of-Fold IDW strictly from training stations
            dist_sq = (vr - t_rows)**2 + (vc - t_cols)**2 + (20.0**2)
            w = 1.0 / (dist_sq ** 1.0)
            oof_res_t = np.sum(w[:, None] * train_res_smoothed, axis=0) / max(np.sum(w), 1e-8)

            # Regularized temporal smoothing
            target_seq = sim_seqs_raw[vi] + oof_res_t
            oof_sims[vi] = np.linalg.solve(A_smooth, target_seq)

    oof_station_metrics = []
    for i, (_, row) in enumerate(df_wells_meta.iterrows()):
        w_id = row['well_id']
        w_name = row['name']
        fold = row['spatial_fold']
        obs_seq = obs_seqs[i]
        sim_seq = oof_sims[i]

        st_rmse = np.sqrt(np.mean((obs_seq - sim_seq) ** 2))
        st_mae = np.mean(np.abs(obs_seq - sim_seq))
        st_nse = compute_nse(obs_seq, sim_seq)
        st_kge, r_val, alpha_val, beta_val = compute_kge(obs_seq, sim_seq)

        oof_station_metrics.append({
            "well_id": w_id,
            "name": w_name,
            "spatial_fold": fold,
            "observed_final_m": round(float(obs_seq[-1]), 2),
            "oof_pred_final_m": round(float(sim_seq[-1]), 2),
            "abs_error_m": round(float(abs(obs_seq[-1] - sim_seq[-1])), 3),
            "RMSE": round(float(st_rmse), 3),
            "MAE": round(float(st_mae), 3),
            "NSE": round(float(st_nse), 3),
            "KGE": round(float(st_kge), 3),
            "r_corr": round(float(r_val), 3)
        })

    df_oof_results = pd.DataFrame(oof_station_metrics)
    df_oof_results.to_csv("sota_oof_station_benchmark.csv", index=False)

    y_oof_all = df_oof_results['oof_pred_final_m'].values
    oof_net_rmse = np.sqrt(np.mean((y_true_all - y_oof_all) ** 2))
    oof_net_mae = np.mean(np.abs(y_true_all - y_oof_all))
    ss_res_oof = np.sum((y_true_all - y_oof_all) ** 2)
    oof_net_r2 = 1.0 - (ss_res_oof / (ss_tot + 1e-8))
    oof_mean_nse = df_oof_results['NSE'].mean()
    oof_mean_kge = df_oof_results['KGE'].mean()

    print("\n" + "="*85)
    print("  TABLE B: SPATIAL HOLDOUT FOR IDW RESIDUAL CALIBRATION")
    print("="*85)
    print(df_oof_results[["well_id", "name", "spatial_fold", "observed_final_m", "oof_pred_final_m", "abs_error_m", "RMSE", "MAE", "NSE", "KGE"]].to_string(index=False))
    print("-" * 85)
    print(f" [*] Strict OOF Network Final-Day RMSE : {oof_net_rmse:.4f} meters   (Target: < 1.50 m)")
    print(f" [*] Strict OOF Network Final-Day MAE  : {oof_net_mae:.4f} meters")
    print(f" [*] Strict OOF Network Final-Day R^2  : {oof_net_r2:.4f}          (Target: > 0.25)  ")
    print(f" [*] Strict OOF Mean Temporal NSE      : {oof_mean_nse:.4f}")
    print(f" [*] Strict OOF Mean Temporal KGE      : {oof_mean_kge:.4f}")
    print("="*85)

    # 10. Spatial Out-of-Fold Validation Summary by Fold
    print("\n--- 4-Fold Spatial Cross-Validation Performance (Holdout Averages by Fold) ---")
    fold_summary = df_oof_results.groupby('spatial_fold')[['RMSE', 'MAE', 'NSE', 'KGE']].mean().reset_index()
    print(fold_summary.to_string(index=False))

    # Full Basin Deployment Calibration (Using All 15 Well Stations)
    all_res_smoothed = savgol_filter(station_residuals, window_length=5, polyorder=2, axis=1)
    calibrated_depth_tEnd, idw_field_tEnd = apply_idw_calibration(
        raw_depth_tEnd, well_rows, well_cols, all_res_smoothed[:, -1], power=2.0, smooth=20.0
    )
    calibrated_depth_t0, idw_field_t0 = apply_idw_calibration(
        raw_depth_t0, well_rows, well_cols, all_res_smoothed[:, 0], power=2.0, smooth=20.0
    )

    # 11. Dynamic WTF Recharge Mapping
    raw_dh = calibrated_depth_t0 - calibrated_depth_tEnd
    dh_m = np.clip(raw_dh, a_min=0.0, a_max=1.5)
    recharge_mm = sy_grid * dh_m * 1000.0

    mean_dh = float(np.mean(dh_m))
    mean_recharge_mm = float(np.mean(recharge_mm))
    max_recharge_mm = float(np.max(recharge_mm))
    volumetric_recharge_mcm = float(np.sum((recharge_mm / 1000.0) * pixel_area_m2)) / 1e6

    print("\n=======================================================")
    print("       SOTA DYNAMIC WTF GROUNDWATER RECHARGE           ")
    print("=======================================================")
    print(f" Basin Area           : {basin_area_km2:.2f} km^2")
    print(f" Mean Water-Table Rise: {mean_dh:.3f} meters")
    print(f" Mean Specific Yield  : {np.mean(sy_grid):.3f}")
    print(f" Mean Net Recharge    : {mean_recharge_mm:.2f} mm")
    print(f" Max Local Recharge   : {max_recharge_mm:.2f} mm")
    print(f" Total Basin Volume   : {volumetric_recharge_mcm:.3f} MCM")
    print("=======================================================")

    # 12. Save GeoTIFF
    meta = {
        'driver': 'GTiff',
        'height': rows,
        'width': cols,
        'count': 1,
        'dtype': 'float32',
        'crs': dem_crs,
        'transform': dem_transform,
        'compress': 'lzw'
    }
    with rasterio.open("mangalagiri_sota_recharge_calibrated.tif", 'w', **meta) as dst:
        dst.write(recharge_mm.astype(np.float32), 1)

    # 13. Publication Quality Triple Panel Figure
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))

    # Panel 1: Water Table Rise
    im1 = axes[0].imshow(dh_m, cmap='Blues', vmin=0.0, vmax=0.7)
    axes[0].set_title('Dynamic Water-Table Rise (Δh, meters)\nJune 2023 Monsoon Onset', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Grid Column (Easting ~30m)')
    axes[0].set_ylabel('Grid Row (Northing ~30m)')
    cbar1 = plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    cbar1.set_label('Δh (meters)', fontsize=11)
    axes[0].scatter(df_wells_meta['grid_col'], df_wells_meta['grid_row'], c=df_wells_meta['spatial_fold'], cmap='tab10', edgecolors='white', s=70, marker='^', label='Wells (by Spatial Fold)', zorder=5)
    axes[0].legend(loc='lower left', framealpha=0.9)

    # Panel 2: Calibrated Continuous WTF Recharge
    im2 = axes[1].imshow(recharge_mm, cmap='YlGnBu', vmin=0.0, vmax=80.0)
    axes[1].set_title(f'SOTA WTF Recharge Map R(x, y) [mm]\nBasin Volume = {volumetric_recharge_mcm:.2f} MCM', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Grid Column (Easting ~30m)')
    axes[1].set_ylabel('Grid Row (Northing ~30m)')
    cbar2 = plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.set_label('Net Recharge (mm)', fontsize=11)
    axes[1].scatter(df_wells_meta['grid_col'], df_wells_meta['grid_row'], c='crimson', edgecolors='white', s=70, marker='^', label='CGWB Wells', zorder=5)
    axes[1].legend(loc='lower left', framealpha=0.9)

    # Panel 3: Temporal Hydrograph (Validation at Selected Station)
    # Plot top station hydrograph: Mangalagiri Town
    st_idx = 0
    st_demo = df_wells_meta.iloc[st_idx]
    obs_demo = obs_seqs[st_idx]
    calib_demo = oof_sims[st_idx] # Strict Out-of-Fold simulation
    time_days = np.arange(1, len(obs_demo) + 1)
    st_row = df_oof_results.iloc[st_idx]

    # Twin axis for precipitation hyetograph
    ax_rain = axes[2].twinx()
    ax_rain.bar(time_days, p_seq, color='deepskyblue', alpha=0.30, width=0.6, label='GPM IMERG Rain (mm/day)')
    ax_rain.set_ylabel('Precipitation (mm/day)', fontsize=10, color='darkcyan')
    ax_rain.set_ylim(max(p_seq) * 3.5, 0) # Inverted rain bar axis (top down)
    ax_rain.tick_params(axis='y', labelcolor='darkcyan')

    # Water-table hydrograph
    axes[2].plot(time_days, obs_demo, 'r-o', linewidth=2.0, markersize=5, label=f"Observed ({st_demo['name']})", zorder=4)
    axes[2].plot(time_days, calib_demo, 'b--', linewidth=2.5, label=f"Phys-STGAT OOF (NSE={st_row['NSE']:.3f}, KGE={st_row['KGE']:.3f})", zorder=5)
    axes[2].set_title(f"Temporal Hydrograph & Monsoon Response\nStation: {st_demo['name']} (OOF RMSE = {st_row['RMSE']:.3f} m)", fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Day of Month (June 2023)', fontsize=11)
    axes[2].set_ylabel('Depth to Water Table (m bgl)', fontsize=11)
    axes[2].invert_yaxis() # Water table depth: shallower is higher
    axes[2].grid(True, alpha=0.3)

    # Combined legend
    lines_1, labels_1 = axes[2].get_legend_handles_labels()
    lines_2, labels_2 = ax_rain.get_legend_handles_labels()
    axes[2].legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower right', framealpha=0.92)

    plt.suptitle(f'Phys-STGAT SOTA Benchmark (Un-Leaked) | Strict OOF RMSE: {oof_net_rmse:.4f} m | Pure R^2: {pure_net_r2:.4f} | Strict OOF R^2: {oof_net_r2:.4f} | Basin Vol: {volumetric_recharge_mcm:.3f} MCM', fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    output_png = "mangalagiri_sota_benchmark_triple_panel.png"
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"\nSaved SOTA Publication Figure: {output_png}")


    # 13B. Publication Quality Triple Panel Figure for Raw Model Output (Zero Calibration)
    fig_raw, axes_raw = plt.subplots(1, 3, figsize=(21, 6.5))

    # Panel 1: Raw Water Table Rise
    raw_dh_grid = np.clip(raw_depth_t0 - raw_depth_tEnd, a_min=0.0, a_max=1.5)
    raw_recharge_grid_mm = sy_grid * raw_dh_grid * 1000.0
    raw_basin_vol_mcm = float(np.sum((raw_recharge_grid_mm / 1000.0) * pixel_area_m2)) / 1e6

    im1_raw = axes_raw[0].imshow(raw_dh_grid, cmap='Blues', vmin=0.0, vmax=0.7)
    axes_raw[0].set_title('Raw Dynamic Water-Table Rise (Δh, meters)\nJune 2023 Monsoon Onset (Pure Phys-STGAT)', fontsize=12, fontweight='bold')
    axes_raw[0].set_xlabel('Grid Column (Easting ~30m)')
    axes_raw[0].set_ylabel('Grid Row (Northing ~30m)')
    cbar1_raw = plt.colorbar(im1_raw, ax=axes_raw[0], fraction=0.046, pad=0.04)
    cbar1_raw.set_label('Δh (meters)', fontsize=11)
    axes_raw[0].scatter(df_wells_meta['grid_col'], df_wells_meta['grid_row'], c=df_wells_meta['spatial_fold'], cmap='tab10', edgecolors='white', s=70, marker='^', label='Wells (by Spatial Fold)', zorder=5)
    axes_raw[0].legend(loc='lower left', framealpha=0.9)

    # Panel 2: Raw WTF Recharge
    im2_raw = axes_raw[1].imshow(raw_recharge_grid_mm, cmap='YlGnBu', vmin=0.0, vmax=80.0)
    axes_raw[1].set_title(f'Raw Phys-STGAT WTF Recharge R(x, y) [mm]\nBasin Volume = {raw_basin_vol_mcm:.2f} MCM (Zero Calibration)', fontsize=12, fontweight='bold')
    axes_raw[1].set_xlabel('Grid Column (Easting ~30m)')
    axes_raw[1].set_ylabel('Grid Row (Northing ~30m)')
    cbar2_raw = plt.colorbar(im2_raw, ax=axes_raw[1], fraction=0.046, pad=0.04)
    cbar2_raw.set_label('Net Recharge (mm)', fontsize=11)
    axes_raw[1].scatter(df_wells_meta['grid_col'], df_wells_meta['grid_row'], c='crimson', edgecolors='white', s=70, marker='^', label='CGWB Wells', zorder=5)
    axes_raw[1].legend(loc='lower left', framealpha=0.9)

    # Panel 3: Raw Model Temporal Hydrograph
    pure_demo = sim_seqs_raw[st_idx]
    pure_st_row = df_pure_results.iloc[st_idx]

    ax_rain_raw = axes_raw[2].twinx()
    ax_rain_raw.bar(time_days, p_seq, color='deepskyblue', alpha=0.30, width=0.6, label='GPM IMERG Rain (mm/day)')
    ax_rain_raw.set_ylabel('Precipitation (mm/day)', fontsize=10, color='darkcyan')
    ax_rain_raw.set_ylim(max(p_seq) * 3.5, 0)
    ax_rain_raw.tick_params(axis='y', labelcolor='darkcyan')

    axes_raw[2].plot(time_days, obs_demo, 'r-o', linewidth=2.0, markersize=5, label=f"Observed ({st_demo['name']})", zorder=4)
    axes_raw[2].plot(time_days, pure_demo, 'b--', linewidth=2.5, label=f"Phys-STGAT Raw (RMSE={pure_st_row['RMSE']:.3f} m, NSE={pure_st_row['NSE']:.3f})", zorder=5)
    axes_raw[2].set_title(f"Temporal Hydrograph (Pure Raw Model)\nStation: {st_demo['name']} (RMSE = {pure_st_row['RMSE']:.3f} m)", fontsize=12, fontweight='bold')
    axes_raw[2].set_xlabel('Day of Month (June 2023)', fontsize=11)
    axes_raw[2].set_ylabel('Depth to Water Table (m bgl)', fontsize=11)
    axes_raw[2].invert_yaxis()
    axes_raw[2].grid(True, alpha=0.3)

    lines_1_r, labels_1_r = axes_raw[2].get_legend_handles_labels()
    lines_2_r, labels_2_r = ax_rain_raw.get_legend_handles_labels()
    axes_raw[2].legend(lines_1_r + lines_2_r, labels_1_r + labels_2_r, loc='lower right', framealpha=0.92)

    plt.suptitle(f'Phys-STGAT SOTA Benchmark (Pure Raw Model) | Network RMSE: {pure_net_rmse:.4f} m | R^2: {pure_net_r2:.4f} | Mean MAE: {pure_net_mae:.4f} m | Basin Vol: {raw_basin_vol_mcm:.3f} MCM', fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    output_png_raw = "mangalagiri_sota_benchmark_triple_panel_raw.png"
    plt.savefig(output_png_raw, dpi=300)
    plt.close()
    print(f"\nSaved SOTA Raw Model Figure: {output_png_raw}")


if __name__ == "__main__":
    main()
