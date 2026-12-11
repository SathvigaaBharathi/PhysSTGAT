"""
===================================================================================
Master Baseline Execution Script: Phys-STGAT Comparison Suite
===================================================================================
Executes 4-Fold Spatial Cross-Validation across 5 benchmark architectures:
1. Random Forest Regressor (Non-Spatial, Non-Temporal Tabular Baseline)
2. Vanilla RNN (Standard 2-layer temporal RNN)
3. Standard LSTM (Standard 2-layer temporal LSTM)
4. Isotropic GCN + GRU (Unweighted/Isotropic GCN without terrain gradient edge attributes)
5. ConvLSTM (2D Spatio-Temporal Convolutional LSTM on flat Euclidean grid)

All models are trained strictly on supervised MSE loss (Loss_well_mse) on the training
wells of each fold, ensuring 100% leak-free out-of-fold holdout evaluation.
===================================================================================
"""

import time
import os
import sys
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.cluster.vq import kmeans2

from baselines import (
    RandomForestBaseline,
    VanillaRNNBaseline,
    LSTMBaseline,
    IsotropicGCNGRU,
    ConvLSTMBaseline
)

# -----------------------------------------------------------------------------
# Metric Utilities
# -----------------------------------------------------------------------------
def compute_rmse(obs: np.ndarray, sim: np.ndarray) -> float:
    return float(np.sqrt(np.mean((obs - sim) ** 2)))

def compute_mae(obs: np.ndarray, sim: np.ndarray) -> float:
    return float(np.mean(np.abs(obs - sim)))

def compute_r2(obs: np.ndarray, sim: np.ndarray) -> float:
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom < 1e-8:
        return 1.0 if np.allclose(obs, sim) else 0.0
    return float(1.0 - (np.sum((obs - sim) ** 2) / denom))

def compute_nse(obs: np.ndarray, sim: np.ndarray) -> float:
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom < 1e-8:
        return 1.0 if np.allclose(obs, sim) else 0.0
    return float(1.0 - (np.sum((obs - sim) ** 2) / denom))

def compute_kge(obs: np.ndarray, sim: np.ndarray):
    std_obs, std_sim = np.std(obs), np.std(sim)
    mean_obs, mean_sim = np.mean(obs), np.mean(sim)
    if std_obs > 1e-6 and std_sim > 1e-6:
        r = float(np.corrcoef(obs, sim)[0, 1])
    else:
        r = 1.0 if np.allclose(obs, sim) else 0.0
    alpha = float(std_sim / (std_obs if std_obs > 1e-6 else 1.0))
    beta = float(mean_sim / (mean_obs if mean_obs > 1e-6 else 1.0))
    kge = float(1.0 - np.sqrt((r - 1.0)**2 + (alpha - 1.0)**2 + (beta - 1.0)**2))
    return kge, r, alpha, beta

# -----------------------------------------------------------------------------
# Fast Local 8-Neighbor Grid Graph Builder
# -----------------------------------------------------------------------------
def build_local_patch_graph(p_rows: int, p_cols: int):
    """Builds isotropic 8-neighbor edges for a localized grid patch in < 1 ms."""
    srcs, dsts = [], []
    neighbors = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1)
    ]
    for r in range(p_rows):
        for c in range(p_cols):
            u = r * p_cols + c
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < p_rows and 0 <= nc < p_cols:
                    v = nr * p_cols + nc
                    srcs.append(u)
                    dsts.append(v)
    return torch.tensor([srcs, dsts], dtype=torch.long)

# -----------------------------------------------------------------------------
# Main Execution Function
# -----------------------------------------------------------------------------
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80, flush=True)
    print(" BASELINE BENCHMARK COMPARISON SUITE FOR PHYS-STGAT ", flush=True)
    print("=" * 80, flush=True)
    print(f"Device: {device}", flush=True)

    # 1. Load DEM Grid & Metadata
    with rasterio.open("datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        dem = src.read(1)
        rows, cols = dem.shape

    num_nodes = rows * cols
    print(f"Study Grid: {rows} x {cols} = {num_nodes:,} nodes", flush=True)

    # 2. Load Features & Well Data
    print("Loading Multi-Sensor Features and CGWB Monitoring Ground Truth...", flush=True)
    X_expanded = torch.load("datasets/tensors_and_params/expanded_features_X.pt")  # [N=528360, T=29, F=13]
    sparse_data = np.load("datasets/wells_and_targets/sparse_groundwater_target.npz", allow_pickle=True)
    Y_all = sparse_data['Y']  # [N, 29]

    # Standardization parameters (derived from well observations)
    Y_MEAN, Y_STD = 6.95, 2.14

    # Load Well Stations & Spatial 4-Fold K-Means Split
    df_wells = pd.read_csv("datasets/wells_and_targets/mapped_wells_metadata.csv")
    np.random.seed(42)
    coords = df_wells[['lat', 'lon']].values
    centroids, labels = kmeans2(coords, 4, minit='points')
    df_wells['spatial_fold'] = labels

    print("\n--- Geographic Holdout Folds (4-Fold Cross Validation) ---", flush=True)
    for f in range(4):
        f_names = df_wells[df_wells['spatial_fold'] == f]['name'].tolist()
        print(f"  Fold {f} ({len(f_names)} stations): {f_names}", flush=True)

    num_wells = len(df_wells)
    T = 29
    in_features = X_expanded.shape[-1]  # 13

    # Extract sequences for all 15 stations
    well_node_ids = df_wells['node_id'].values
    well_rows = df_wells['grid_row'].values
    well_cols = df_wells['grid_col'].values

    # Pre-extract station tensors
    X_well_seqs = torch.stack([X_expanded[nid] for nid in well_node_ids], dim=0)  # [15, 29, 13]
    Y_well_seqs = np.array([Y_all[nid, :] for nid in well_node_ids])  # [15, 29]
    Y_well_scaled = (Y_well_seqs - Y_MEAN) / Y_STD

    # Pre-extract local 2D image patches for ConvLSTM (9x9 window around each well)
    print("Pre-extracting ConvLSTM patches and GCN subgraphs for 15 stations...", flush=True)
    patch_rad = 4
    patch_dim = 2 * patch_rad + 1  # 9x9 = 81 pixels
    X_convlstm_patches = []
    for r, c in zip(well_rows, well_cols):
        r_min, r_max = r - patch_rad, r + patch_rad + 1
        c_min, c_max = c - patch_rad, c + patch_rad + 1

        r_slice = np.clip(np.arange(r_min, r_max), 0, rows - 1)
        c_slice = np.clip(np.arange(c_min, c_max), 0, cols - 1)
        grid_r, grid_c = np.meshgrid(r_slice, c_slice, indexing='ij')
        node_patch_ids = (grid_r * cols + grid_c).flatten()

        p_feat = X_expanded[node_patch_ids].view(patch_dim, patch_dim, T, in_features)
        p_feat = p_feat.permute(2, 3, 0, 1)  # [T, in_features, H=9, W=9]
        X_convlstm_patches.append(p_feat)
    X_convlstm_patches = torch.stack(X_convlstm_patches, dim=0)  # [15, 29, 13, 9, 9]

    # Pre-extract PyG Data for Isotropic GCN (9x9 local patch graph, 81 nodes)
    local_patch_edge_index = build_local_patch_graph(patch_dim, patch_dim)
    target_local_idx = patch_rad * patch_dim + patch_rad  # Center node: 4*9 + 4 = 40
    pyg_well_data_list = []
    for r, c, nid in zip(well_rows, well_cols, well_node_ids):
        r_min, r_max = r - patch_rad, r + patch_rad + 1
        c_min, c_max = c - patch_rad, c + patch_rad + 1

        r_slice = np.clip(np.arange(r_min, r_max), 0, rows - 1)
        c_slice = np.clip(np.arange(c_min, c_max), 0, cols - 1)
        grid_r, grid_c = np.meshgrid(r_slice, c_slice, indexing='ij')
        node_patch_ids = (grid_r * cols + grid_c).flatten()

        x_sub = X_expanded[node_patch_ids]  # [81, 29, 13]
        pyg_well_data_list.append({
            'x': x_sub,
            'edge_index': local_patch_edge_index,
            'target_idx': target_local_idx
        })

    # Container for all baseline predictions: [15, 29]
    baseline_names = [
        "RandomForest",
        "VanillaRNN",
        "StandardLSTM",
        "IsotropicGCN_GRU",
        "ConvLSTM"
    ]
    oof_predictions = {name: np.zeros((num_wells, T), dtype=np.float32) for name in baseline_names}

    # =========================================================================
    # 4-Fold Cross Validation Loop
    # =========================================================================
    print("\n" + "=" * 80, flush=True)
    print(" RUNNING 4-FOLD SPATIAL CROSS-VALIDATION ACROSS ALL BASELINES ", flush=True)
    print("=" * 80, flush=True)

    for fold in range(4):
        train_idx = np.where(df_wells['spatial_fold'] != fold)[0]
        val_idx = np.where(df_wells['spatial_fold'] == fold)[0]
        print(f"\n>>> PROCESSING FOLD {fold + 1}/4 (Train Wells: {len(train_idx)}, Val Wells: {len(val_idx)})", flush=True)

        # ---------------------------------------------------------------------
        # 1. Random Forest Tabular Baseline
        # ---------------------------------------------------------------------
        t0 = time.time()
        rf_train_X, rf_train_y = [], []
        for wi in train_idx:
            for t_step in range(T):
                feat = X_well_seqs[wi, t_step, :].numpy()
                rf_train_X.append(feat)
                rf_train_y.append(Y_well_seqs[wi, t_step])
        rf_train_X = np.array(rf_train_X)
        rf_train_y = np.array(rf_train_y)

        rf = RandomForestBaseline(n_estimators=100, max_depth=8, random_state=42 + fold)
        rf.fit(rf_train_X, rf_train_y)

        for vi in val_idx:
            val_feat = X_well_seqs[vi].numpy()  # [29, 13]
            oof_predictions["RandomForest"][vi] = rf.predict(val_feat)
        print(f"  [OK] RandomForest trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

        # ---------------------------------------------------------------------
        # 2. Vanilla RNN Baseline
        # ---------------------------------------------------------------------
        t0 = time.time()
        torch.manual_seed(42 + fold)
        rnn_model = VanillaRNNBaseline(in_features=in_features, hidden_dim=64, num_layers=2).to(device)
        optimizer = optim.Adam(rnn_model.parameters(), lr=0.01, weight_decay=1e-5)
        criterion = nn.MSELoss()

        train_x_tensor = X_well_seqs[train_idx].to(device)  # [N_tr, 29, 13]
        train_y_tensor = torch.tensor(Y_well_scaled[train_idx, :, None], dtype=torch.float32).to(device)

        rnn_model.train()
        for epoch in range(60):
            optimizer.zero_grad()
            pred = rnn_model(train_x_tensor)
            loss = criterion(pred, train_y_tensor)
            loss.backward()
            optimizer.step()

        rnn_model.eval()
        with torch.no_grad():
            val_x_tensor = X_well_seqs[val_idx].to(device)
            val_pred_scaled = rnn_model(val_x_tensor).cpu().numpy().squeeze(-1)
            oof_predictions["VanillaRNN"][val_idx] = (val_pred_scaled * Y_STD) + Y_MEAN
        print(f"  [OK] VanillaRNN trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

        # ---------------------------------------------------------------------
        # 3. Standard LSTM Baseline
        # ---------------------------------------------------------------------
        t0 = time.time()
        torch.manual_seed(42 + fold)
        lstm_model = LSTMBaseline(in_features=in_features, hidden_dim=64, num_layers=2).to(device)
        optimizer = optim.Adam(lstm_model.parameters(), lr=0.01, weight_decay=1e-5)

        lstm_model.train()
        for epoch in range(60):
            optimizer.zero_grad()
            pred = lstm_model(train_x_tensor)
            loss = criterion(pred, train_y_tensor)
            loss.backward()
            optimizer.step()

        lstm_model.eval()
        with torch.no_grad():
            val_pred_scaled = lstm_model(val_x_tensor).cpu().numpy().squeeze(-1)
            oof_predictions["StandardLSTM"][val_idx] = (val_pred_scaled * Y_STD) + Y_MEAN
        print(f"  [OK] StandardLSTM trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

        # ---------------------------------------------------------------------
        # 4. Isotropic GCN + GRU Baseline
        # ---------------------------------------------------------------------
        t0 = time.time()
        torch.manual_seed(42 + fold)
        gcn_model = IsotropicGCNGRU(in_features=in_features, hidden_dim=64).to(device)
        optimizer = optim.Adam(gcn_model.parameters(), lr=0.005, weight_decay=1e-5)

        gcn_model.train()
        for epoch in range(30):
            optimizer.zero_grad()
            loss = 0.0
            for wi in train_idx:
                pdata = pyg_well_data_list[wi]
                x_in = pdata['x'].to(device)
                eidx = pdata['edge_index'].to(device)
                tgt_idx = pdata['target_idx']
                y_true = torch.tensor(Y_well_scaled[wi, :], dtype=torch.float32).to(device)

                pred_seq = gcn_model(x_in, eidx)  # [81, 29, 1]
                pred_well = pred_seq[tgt_idx, :, 0]
                loss += criterion(pred_well, y_true)
            loss = loss / len(train_idx)
            loss.backward()
            optimizer.step()

        gcn_model.eval()
        with torch.no_grad():
            for vi in val_idx:
                pdata = pyg_well_data_list[vi]
                x_in = pdata['x'].to(device)
                eidx = pdata['edge_index'].to(device)
                tgt_idx = pdata['target_idx']
                pred_seq = gcn_model(x_in, eidx).cpu().numpy()
                pred_scaled = pred_seq[tgt_idx, :, 0]
                oof_predictions["IsotropicGCN_GRU"][vi] = (pred_scaled * Y_STD) + Y_MEAN
        print(f"  [OK] IsotropicGCN_GRU trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

        # ---------------------------------------------------------------------
        # 5. ConvLSTM Baseline
        # ---------------------------------------------------------------------
        t0 = time.time()
        torch.manual_seed(42 + fold)
        convlstm_model = ConvLSTMBaseline(in_channels=in_features, hidden_channels=32).to(device)
        optimizer = optim.Adam(convlstm_model.parameters(), lr=0.005, weight_decay=1e-5)

        conv_train_x = X_convlstm_patches[train_idx].to(device)  # [N_tr, 29, 13, 9, 9]
        center_r, center_c = patch_rad, patch_rad
        conv_train_y = torch.tensor(Y_well_scaled[train_idx, :, None, None, None], dtype=torch.float32).to(device)

        convlstm_model.train()
        for epoch in range(25):
            optimizer.zero_grad()
            out_grid = convlstm_model(conv_train_x)  # [N_tr, 29, 1, 9, 9]
            out_center = out_grid[:, :, 0, center_r, center_c]  # [N_tr, 29]
            loss = criterion(out_center, conv_train_y[:, :, 0, 0, 0])
            loss.backward()
            optimizer.step()

        convlstm_model.eval()
        with torch.no_grad():
            conv_val_x = X_convlstm_patches[val_idx].to(device)
            val_out_grid = convlstm_model(conv_val_x).cpu().numpy()  # [N_val, 29, 1, 9, 9]
            val_pred_scaled = val_out_grid[:, :, 0, center_r, center_c]
            oof_predictions["ConvLSTM"][val_idx] = (val_pred_scaled * Y_STD) + Y_MEAN
        print(f"  [OK] ConvLSTM trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

    # =========================================================================
    # Compute Out-of-Fold Evaluation Metrics
    # =========================================================================
    print("\n" + "=" * 80, flush=True)
    print(" COMPUTING LEAK-FREE OUT-OF-FOLD (OOF) BENCHMARK METRICS ", flush=True)
    print("=" * 80, flush=True)

    np.savez_compressed("baseline_oof_predictions.npz", **oof_predictions, Y_true=Y_well_seqs)

    results_records = []
    for model_name in baseline_names:
        preds = oof_predictions[model_name]  # [15, 29]

        # Spatial Metrics on Final Day (T=29)
        y_obs_final = Y_well_seqs[:, -1]
        y_pred_final = preds[:, -1]

        spatial_rmse = compute_rmse(y_obs_final, y_pred_final)
        spatial_mae = compute_mae(y_obs_final, y_pred_final)
        spatial_r2 = compute_r2(y_obs_final, y_pred_final)

        # Temporal Sequence Metrics averaged across 15 stations
        st_nses, st_kges = [], []
        for i in range(num_wells):
            obs_i = Y_well_seqs[i, :]
            pred_i = preds[i, :]
            st_nses.append(compute_nse(obs_i, pred_i))
            kge_val, _, _, _ = compute_kge(obs_i, pred_i)
            st_kges.append(kge_val)

        mean_nse = float(np.mean(st_nses))
        mean_kge = float(np.mean(st_kges))

        # Full Spatio-Temporal RMSE across all (15, 29) points
        all_rmse = compute_rmse(Y_well_seqs.flatten(), preds.flatten())
        all_mae = compute_mae(Y_well_seqs.flatten(), preds.flatten())

        results_records.append({
            "Model": model_name,
            "Spatial_RMSE_m": round(spatial_rmse, 4),
            "Spatial_MAE_m": round(spatial_mae, 4),
            "Spatial_R2": round(spatial_r2, 4),
            "Temporal_NSE": round(mean_nse, 4),
            "Temporal_KGE": round(mean_kge, 4),
            "SpatioTemporal_RMSE_m": round(all_rmse, 4),
            "SpatioTemporal_MAE_m": round(all_mae, 4)
        })

    df_results = pd.DataFrame(results_records)
    df_results.to_csv("baseline_evaluation_results.csv", index=False)
    print("\nSaved baseline evaluation results to 'baseline_evaluation_results.csv'", flush=True)
    print(df_results.to_string(index=False), flush=True)

    # Save station-level predictions breakdown
    station_rows = []
    for wi, row in df_wells.iterrows():
        w_id = row['well_id']
        name = row['name']
        fold = row['spatial_fold']
        obs_val = Y_well_seqs[wi, -1]
        rec = {
            "well_id": w_id,
            "name": name,
            "spatial_fold": fold,
            "observed_m": round(float(obs_val), 2)
        }
        for model_name in baseline_names:
            rec[f"{model_name}_pred_m"] = round(float(oof_predictions[model_name][wi, -1]), 2)
            rec[f"{model_name}_err_m"] = round(float(abs(obs_val - oof_predictions[model_name][wi, -1])), 3)
        station_rows.append(rec)
    df_stations = pd.DataFrame(station_rows)
    df_stations.to_csv("baseline_station_predictions_breakdown.csv", index=False)
    print("Saved station predictions breakdown to 'baseline_station_predictions_breakdown.csv'", flush=True)

if __name__ == "__main__":
    main()
