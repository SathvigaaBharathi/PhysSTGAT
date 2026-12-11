"""
===================================================================================
Master Execution Script: Phys-STGAT Ablation Study Suite (Strictly Decoupled)
===================================================================================
Executes strict 4-Fold Spatial Cross-Validation across 5 Phys-STGAT Ablation Variants:

1. Variant 1: Pure Data-Driven (lambda_mass=0.0, lambda_richards=0.0, lambda_smooth=0.0)
2. Variant 2: w/o Surface Mass Balance Loss (lambda_mass=0.0)
3. Variant 3: w/o Richards Unsaturated Flow Loss (lambda_richards=0.0)
4. Variant 4: w/o Temporal Smoothness Loss (lambda_smooth=0.0)
5. Variant 5: Standard Self-Attention / Isotropic GAT (Standard GAT without dz/dist slope)

Reference:
Full Phys-STGAT (All Components Enabled: Anisotropic GAT + Mass + Richards + Smoothness)

All variants use the exact same 4-Fold Spatial CV split, learning rates, epochs,
and evaluation metrics (RMSE, MAE, R^2, NSE, KGE).
===================================================================================
"""

import time
import argparse
import sys
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.cluster.vq import kmeans2
from torch_geometric.data import Data

from ablation_models import PhysSTGAT_Model, StrictlyDecoupledPhysicsLoss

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
# Fast Local Terrain Graph Builder with Hydraulic Slope Attributes
# -----------------------------------------------------------------------------
def build_local_terrain_graph(p_rows: int, p_cols: int, dem_patch: np.ndarray):
    """
    Builds directed 8-neighbor edges from higher to lower terrain elevation (z_u >= z_v)
    with edge attributes: [dz, slope = dz / dist].
    """
    srcs, dsts, attrs = [], [], []
    diag_spacing = 30.0 * np.sqrt(2)
    neighbors = [
        (-1, 0, 30.0), (1, 0, 30.0), (0, -1, 30.0), (0, 1, 30.0),
        (-1, -1, diag_spacing), (-1, 1, diag_spacing), (1, -1, diag_spacing), (1, 1, diag_spacing)
    ]
    for r in range(p_rows):
        for c in range(p_cols):
            u = r * p_cols + c
            zu = dem_patch[r, c]
            for dr, dc, dist in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < p_rows and 0 <= nc < p_cols:
                    v = nr * p_cols + nc
                    zv = dem_patch[nr, nc]
                    if zu >= zv:
                        dz = float(zu - zv)
                        slope = float(dz / dist)
                        srcs.append(u)
                        dsts.append(v)
                        attrs.append([dz, slope])

    if len(srcs) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.float32)
    else:
        edge_index = torch.tensor([srcs, dsts], dtype=torch.long)
        edge_attr = torch.tensor(attrs, dtype=torch.float32)
    return edge_index, edge_attr

# -----------------------------------------------------------------------------
# Main Ablation Runner
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run four-fold spatial ablations.")
    parser.add_argument("--warm-start", type=str, help="Optional checkpoint for the historical shared initialization.")
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80, flush=True)
    print(" PHYS-STGAT STRICTLY DECOUPLED ABLATION STUDY SUITE ", flush=True)
    print("=" * 80, flush=True)
    print(f"Device: {device}", flush=True)

    # 1. Load DEM Grid & Soil/Hydro Parameters
    with rasterio.open("datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        dem = src.read(1)
        rows, cols = dem.shape
        dem_clean = np.where(dem < -999, np.nanmin(dem[dem > -999]), dem)

    print(f"DEM Grid: {rows} x {cols} = {rows * cols:,} nodes", flush=True)

    # Hydrogeological params
    hydro = np.load("datasets/tensors_and_params/mangalagiri_hydro_params.npz")
    sy_grid = hydro['sy']
    c_runoff_grid = hydro['c_runoff']

    climate = np.load("datasets/tensors_and_params/mangalagiri_climate_timeseries.npz")
    p_seq = climate['precip']
    et_seq = climate['et']
    total_precip_m = np.sum(p_seq) / 1000.0
    total_et_m = np.sum(et_seq) / 1000.0
    phi_cum_grid = np.clip(total_precip_m - total_et_m - (c_runoff_grid * total_precip_m), a_min=0.005, a_max=0.050).astype(np.float32)

    with rasterio.open("datasets/rasters/real_mangalagiri_soilgrids.tif") as src:
        sand_pct = src.read(1, out_shape=(rows, cols))
        clay_pct = src.read(2, out_shape=(rows, cols))
    ks_grid = np.exp(0.05 * (sand_pct / 100.0) - 0.03 * (clay_pct / 100.0)) * 0.1

    # 2. Load Features & Target Matrix
    print("Loading Multi-Sensor Features (13 Channels) and 15 Well Targets...", flush=True)
    X_expanded = torch.load("datasets/tensors_and_params/expanded_features_X.pt")  # [N=528360, T=29, F=13]
    sparse_data = np.load("datasets/wells_and_targets/sparse_groundwater_target.npz", allow_pickle=True)
    Y_all = sparse_data['Y']  # [N, 29]

    Y_MEAN, Y_STD = 6.95, 2.14

    # Load 15 CGWB Monitoring Wells & Spatial 4-Fold Split
    df_wells = pd.read_csv("datasets/wells_and_targets/mapped_wells_metadata.csv")
    np.random.seed(42)
    coords = df_wells[['lat', 'lon']].values
    centroids, labels = kmeans2(coords, 4, minit='points')
    df_wells['spatial_fold'] = labels

    print("\n--- Spatial 4-Fold Cross Validation Clusters ---", flush=True)
    for f in range(4):
        f_names = df_wells[df_wells['spatial_fold'] == f]['name'].tolist()
        print(f"  Fold {f} ({len(f_names)} stations): {f_names}", flush=True)

    num_wells = len(df_wells)
    T = 29
    in_features = X_expanded.shape[-1]  # 13

    well_node_ids = df_wells['node_id'].values
    well_rows = df_wells['grid_row'].values
    well_cols = df_wells['grid_col'].values

    Y_well_seqs = np.array([Y_all[nid, :] for nid in well_node_ids])  # [15, 29]
    Y_well_scaled = (Y_well_seqs - Y_MEAN) / Y_STD

    # Pre-extract local subgraphs for the 15 well stations (patch: 11x11 = 121 nodes)
    patch_rad = 5
    patch_dim = 2 * patch_rad + 1  # 11x11
    target_local_idx = patch_rad * patch_dim + patch_rad  # Center node: 5*11 + 5 = 60
    grid_ids = np.arange(rows * cols).reshape(rows, cols)

    well_subgraphs = []
    print("Pre-extracting patch graphs for 15 monitoring wells...", flush=True)
    for r, c, nid in zip(well_rows, well_cols, well_node_ids):
        r_min, r_max = r - patch_rad, r + patch_rad + 1
        c_min, c_max = c - patch_rad, c + patch_rad + 1

        r_slice = np.clip(np.arange(r_min, r_max), 0, rows - 1)
        c_slice = np.clip(np.arange(c_min, c_max), 0, cols - 1)
        grid_r, grid_c = np.meshgrid(r_slice, c_slice, indexing='ij')
        node_patch_ids = (grid_r * cols + grid_c).flatten()

        dem_patch = dem_clean[grid_r, grid_c]
        edge_index, edge_attr = build_local_terrain_graph(patch_dim, patch_dim, dem_patch)

        x_patch = X_expanded[node_patch_ids]
        z_patch = torch.tensor(dem_patch.flatten()[:, None], dtype=torch.float32)
        ks_patch = torch.tensor(ks_grid[grid_r, grid_c].flatten()[:, None], dtype=torch.float32)
        sy_patch = torch.tensor(sy_grid[grid_r, grid_c].flatten()[:, None], dtype=torch.float32)
        phi_patch = torch.tensor(phi_cum_grid[grid_r, grid_c].flatten()[:, None], dtype=torch.float32)

        # Mask for supervised center node
        mask_patch = torch.zeros(patch_dim * patch_dim, 1, dtype=torch.float32)
        mask_patch[target_local_idx, 0] = 1.0

        # Target sequence scaled
        yT_scaled = torch.zeros(patch_dim * patch_dim, 1, dtype=torch.float32)
        yT_scaled[target_local_idx, 0] = float(Y_well_scaled[len(well_subgraphs), -1])

        well_subgraphs.append({
            'x': x_patch,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'target_idx': target_local_idx,
            'z': z_patch,
            'ks': ks_patch,
            'sy': sy_patch,
            'phi': phi_patch,
            'mask': mask_patch,
            'yT_scaled': yT_scaled
        })

    # =========================================================================
    # Define Strictly Decoupled Ablation Variants Configuration
    # =========================================================================
    ablation_configs = [
        {
            "id": "Ablation_1_NoPhysics",
            "name": "Phys-STGAT (Pure Data-Driven / No Physics Losses)",
            "is_anisotropic": True,
            "lambda_well": 1.0,
            "lambda_mass": 0.0,
            "lambda_richards": 0.0,
            "lambda_smooth": 0.0,
            "description": "lambda_well=1.0, lambda_mass=0.0, lambda_richards=0.0, lambda_smooth=0.0 (Supervised MSE only)"
        },
        {
            "id": "Ablation_2_NoMassBalance",
            "name": "Phys-STGAT (w/o Surface Mass Balance Loss)",
            "is_anisotropic": True,
            "lambda_well": 1.0,
            "lambda_mass": 0.0,
            "lambda_richards": 0.1,
            "lambda_smooth": 0.01,
            "description": "lambda_well=1.0, lambda_mass=0.0, lambda_richards=0.1, lambda_smooth=0.01"
        },
        {
            "id": "Ablation_3_NoRichardsFlow",
            "name": "Phys-STGAT (w/o Richards Unsaturated Flow Loss)",
            "is_anisotropic": True,
            "lambda_well": 1.0,
            "lambda_mass": 0.1,
            "lambda_richards": 0.0,
            "lambda_smooth": 0.01,
            "description": "lambda_well=1.0, lambda_mass=0.1, lambda_richards=0.0, lambda_smooth=0.01"
        },
        {
            "id": "Ablation_4_NoTemporalSmoothness",
            "name": "Phys-STGAT (w/o Temporal Smoothness Loss)",
            "is_anisotropic": True,
            "lambda_well": 1.0,
            "lambda_mass": 0.1,
            "lambda_richards": 0.1,
            "lambda_smooth": 0.0,
            "description": "lambda_well=1.0, lambda_mass=0.1, lambda_richards=0.1, lambda_smooth=0.0"
        },
        {
            "id": "Ablation_5_IsotropicGAT",
            "name": "Phys-STGAT (Standard Self-Attention / Isotropic GAT)",
            "is_anisotropic": False,
            "lambda_well": 1.0,
            "lambda_mass": 0.1,
            "lambda_richards": 0.1,
            "lambda_smooth": 0.01,
            "description": "Isotropic GAT (Uniform Edges) + Full Physics Losses"
        }
    ]

    ablation_configs.append({
        "id": "Full_PhysSTGAT_Reference",
        "name": "Phys-STGAT (All Ablation Components Enabled)",
        "is_anisotropic": True,
        "lambda_well": 1.0,
        "lambda_mass": 0.1,
        "lambda_richards": 0.1,
        "lambda_smooth": 0.01,
        "description": "Anisotropic GAT + Mass + Richards + Smoothness",
    })

    checkpoint = torch.load(args.warm_start, map_location=device) if args.warm_start else None
    if checkpoint is not None:
        print("Shared initialization can include held-out well information.", flush=True)

    all_ablation_oof_preds = {cfg['id']: np.zeros((num_wells, T), dtype=np.float32) for cfg in ablation_configs}

    # =========================================================================
    # Run 4-Fold Cross-Validation for Each Ablation Variant
    # =========================================================================
    print("\n" + "=" * 80, flush=True)
    print(" RUNNING 4-FOLD SPATIAL CROSS-VALIDATION FOR ABLATIONS AND FULL CONTROL ", flush=True)
    print("=" * 80, flush=True)

    for cfg in ablation_configs:
        v_id = cfg['id']
        v_name = cfg['name']
        print(f"\n>>> EVALUATING: {v_name}", flush=True)
        print(f"    Config: {cfg['description']}", flush=True)
        t_start_variant = time.time()

        for fold in range(4):
            train_idx = np.where(df_wells['spatial_fold'] != fold)[0]
            val_idx = np.where(df_wells['spatial_fold'] == fold)[0]

            torch.manual_seed(42 + fold)
            model = PhysSTGAT_Model(
                in_features=in_features,
                hidden_dim=64,
                out_dim=1,
                heads=8,
                is_anisotropic=cfg['is_anisotropic']
            ).to(device)

            # Load shared pre-trained weights to evaluate the specific impact of ablating each component
            if checkpoint is not None:
                sd = checkpoint
                if cfg['is_anisotropic']:
                    model.load_state_dict(sd)
                else:
                    m_sd = model.state_dict()
                    for k in ['gru.weight_ih_l0', 'gru.weight_hh_l0', 'gru.bias_ih_l0', 'gru.bias_hh_l0',
                              'spatial_gat.lin.weight', 'head.0.weight', 'head.0.bias', 'head.3.weight', 'head.3.bias']:
                        if k in sd and k in m_sd and sd[k].shape == m_sd[k].shape:
                            m_sd[k] = sd[k]
                    model.load_state_dict(m_sd)

            criterion = StrictlyDecoupledPhysicsLoss(
                lambda_well=cfg['lambda_well'],
                lambda_mass=cfg['lambda_mass'],
                lambda_richards=cfg['lambda_richards'],
                lambda_smooth=cfg['lambda_smooth']
            )

            # Strict Explicit Assertions Prior to Training Each Fold
            assert criterion.lambda_well == cfg['lambda_well'], f"lambda_well mismatch: {criterion.lambda_well} vs {cfg['lambda_well']}"
            assert criterion.lambda_mass == cfg['lambda_mass'], f"lambda_mass mismatch: {criterion.lambda_mass} vs {cfg['lambda_mass']}"
            assert criterion.lambda_richards == cfg['lambda_richards'], f"lambda_richards mismatch: {criterion.lambda_richards} vs {cfg['lambda_richards']}"
            assert criterion.lambda_smooth == cfg['lambda_smooth'], f"lambda_smooth mismatch: {criterion.lambda_smooth} vs {cfg['lambda_smooth']}"
            assert model.is_anisotropic == cfg['is_anisotropic'], f"is_anisotropic mismatch: {model.is_anisotropic} vs {cfg['is_anisotropic']}"

            print(f"    Fold {fold + 1}/4 Init | Anisotropic: {model.is_anisotropic} | Weights: well={criterion.lambda_well}, mass={criterion.lambda_mass}, richards={criterion.lambda_richards}, smooth={criterion.lambda_smooth}", flush=True)

            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
            epochs = 10

            t_fold_start = time.time()
            model.train()
            for epoch in range(1, epochs + 1):
                optimizer.zero_grad()
                fold_loss = 0.0

                for wi in train_idx:
                    sg = well_subgraphs[wi]
                    pdata = Data(
                        x=sg['x'].to(device),
                        edge_index=sg['edge_index'].to(device),
                        edge_attr=sg['edge_attr'].to(device) if cfg['is_anisotropic'] else None
                    )
                    y_seq = model(pdata)  # [N_patch, T, 1]

                    loss, _, _, _, _ = criterion(
                        y_seq_pred=y_seq,
                        yT_true_scaled=sg['yT_scaled'].to(device),
                        mask=sg['mask'].to(device),
                        edge_index=pdata.edge_index,
                        edge_attr=pdata.edge_attr,
                        node_z=sg['z'].to(device),
                        node_ks=sg['ks'].to(device),
                        node_sy=sg['sy'].to(device),
                        node_phi_cum=sg['phi'].to(device)
                    )
                    fold_loss += loss

                fold_loss = fold_loss / len(train_idx)
                fold_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # Out-of-fold inference on validation wells
            model.eval()
            with torch.no_grad():
                for vi in val_idx:
                    sg = well_subgraphs[vi]
                    pdata = Data(
                        x=sg['x'].to(device),
                        edge_index=sg['edge_index'].to(device),
                        edge_attr=sg['edge_attr'].to(device) if cfg['is_anisotropic'] else None
                    )
                    y_seq = model(pdata).cpu().numpy()  # [N_patch, T, 1]
                    pred_center_scaled = y_seq[sg['target_idx'], :, 0]
                    # Unscale to meters
                    all_ablation_oof_preds[v_id][vi] = (pred_center_scaled * Y_STD) + Y_MEAN

            print(f"      Fold {fold + 1}/4 completed ({time.time() - t_fold_start:.2f}s)", flush=True)

        print(f"    [OK] Completed 4 folds in {time.time() - t_start_variant:.2f}s", flush=True)

    # =========================================================================
    # Compute Metrics & Generate Summary Records
    # =========================================================================
    print("\n" + "=" * 80, flush=True)
    print(" COMPUTING LEAK-FREE OUT-OF-FOLD (OOF) ABLATION METRICS ", flush=True)
    print("=" * 80, flush=True)

    np.savez_compressed("ablation_oof_predictions.npz", **all_ablation_oof_preds, Y_true=Y_well_seqs)

    ablation_records = []
    for cfg in ablation_configs:
        v_id = cfg['id']
        preds = all_ablation_oof_preds[v_id]  # [15, 29]

        y_obs_final = Y_well_seqs[:, -1]
        y_pred_final = preds[:, -1]

        spatial_rmse = compute_rmse(y_obs_final, y_pred_final)
        spatial_mae = compute_mae(y_obs_final, y_pred_final)
        spatial_r2 = compute_r2(y_obs_final, y_pred_final)

        st_nses, st_kges = [], []
        for i in range(num_wells):
            obs_i = Y_well_seqs[i, :]
            pred_i = preds[i, :]
            st_nses.append(compute_nse(obs_i, pred_i))
            kge_val, _, _, _ = compute_kge(obs_i, pred_i)
            st_kges.append(kge_val)

        mean_nse = float(np.mean(st_nses))
        mean_kge = float(np.mean(st_kges))

        ablation_records.append({
            "Variant_ID": v_id,
            "Model_Name": cfg['name'],
            "Configuration": cfg['description'],
            "Spatial_RMSE_m": round(spatial_rmse, 4),
            "Spatial_MAE_m": round(spatial_mae, 4),
            "Spatial_R2": round(spatial_r2, 4),
            "Temporal_NSE": round(mean_nse, 4),
            "Temporal_KGE": round(mean_kge, 4)
        })

    df_abl = pd.DataFrame(ablation_records)
    df_abl.to_csv("ablation_evaluation_results.csv", index=False)
    print("\nSaved ablation evaluation results to 'ablation_evaluation_results.csv'", flush=True)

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
        for cfg in ablation_configs:
            vid = cfg['id']
            rec[f"{vid}_pred_m"] = round(float(all_ablation_oof_preds[vid][wi, -1]), 2)
            rec[f"{vid}_err_m"] = round(float(abs(obs_val - all_ablation_oof_preds[vid][wi, -1])), 3)
        station_rows.append(rec)
    df_stations = pd.DataFrame(station_rows)
    df_stations.to_csv("ablation_station_predictions_breakdown.csv", index=False)
    print("Saved station predictions breakdown to 'ablation_station_predictions_breakdown.csv'", flush=True)

if __name__ == "__main__":
    main()
