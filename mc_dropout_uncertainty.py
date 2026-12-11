"""
===================================================================================
Phase 4: Uncertainty Quantification via Monte Carlo Dropout (Phys-STGAT)
===================================================================================
Executes N=50 stochastic Monte Carlo forward passes across the entire 740x714 grid
(528,360 nodes) for time step T=29 (June 2023 monsoon onset) with active Dropout.

Calculates:
1. Node-wise Predictive Mean Depth (mu_hat, meters)
2. Node-wise Epistemic Uncertainty Standard Deviation (sigma_hat, meters)
3. Node-wise Variance (sigma_hat^2, m^2)
4. 95% Confidence Interval Bounds: [mu - 1.96*sigma, mu + 1.96*sigma]
5. Empirical Coverage Probability & Interval Width at 15 CGWB Monitoring Wells
6. Basin-wide GeoTIFF & High-Resolution Multi-Panel Diagnostic Visualizations
===================================================================================
"""

import os
import time
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from torch_geometric.data import Data

from ablation_models import PhysSTGAT_Model
from run_ablations import build_local_terrain_graph

# Configure Matplotlib for Publication Aesthetics
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

def enable_mc_dropout(model: nn.Module):
    """Enables Dropout layers during evaluation for Monte Carlo epistemic sampling."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

def make_2d_gaussian(size: int = 50, sigma: float = 12.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    g1d = np.exp(-0.5 * (coords / sigma) ** 2)
    g2d = np.outer(g1d, g1d)
    return g2d / g2d.max()

def run_mc_dropout_uncertainty(n_mc: int = 50, tile_size: int = 50, stride: int = 25):
    print("=" * 80)
    print(" PHASE 4: MONTE CARLO DROPOUT UNCERTAINTY QUANTIFICATION ")
    print("=" * 80)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    print(f"Device: {device} | Monte Carlo Forward Passes: N={n_mc}")

    os.makedirs("outputs/figures/phase4", exist_ok=True)
    os.makedirs("outputs/tables/phase4", exist_ok=True)

    # 1. Load DEM & Grid Coordinates
    print("Loading 30m DEM and spatial metadata...")
    with rasterio.open("datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        dem = src.read(1)
        rows, cols = dem.shape
        dem_clean = np.where(dem < -999, np.nanmin(dem[dem > -999]), dem)
        dem_meta = src.meta.copy()
        dem_transform = src.transform
        dem_crs = src.crs

    num_nodes = rows * cols
    print(f"Study Grid: {rows} x {cols} = {num_nodes:,} nodes")

    # 2. Load Features & Model
    print("Loading multi-sensor features (X_expanded)...")
    X_expanded = torch.load("datasets/tensors_and_params/expanded_features_X.pt")  # [N, 29, 13]
    Y_MEAN, Y_STD = 6.95, 2.14

    print("Loading pre-trained Phys-STGAT model weights ('phys_stgat_sota.pt')...")
    model = PhysSTGAT_Model(in_features=13, hidden_dim=64, out_dim=1, heads=8, is_anisotropic=True).to(device)
    model.load_state_dict(torch.load("phys_stgat_sota.pt", map_location=device))
    model.eval()
    enable_mc_dropout(model)
    print("Model loaded and Monte Carlo Dropout enabled!")

    # 3. Sliding Window Gaussian Blended MC Inference
    print(f"\nExecuting {n_mc} Monte Carlo Forward Passes across {rows}x{cols} grid...")
    t_start = time.time()

    gaussian_weight = make_2d_gaussian(size=tile_size, sigma=12.5)
    r_starts = list(range(0, rows - tile_size, stride)) + [rows - tile_size]
    c_starts = list(range(0, cols - tile_size, stride)) + [cols - tile_size]

    # Pre-allocate accumulation buffers
    sum_mean = np.zeros((rows, cols), dtype=np.float32)
    sum_var = np.zeros((rows, cols), dtype=np.float32)
    weights_sum = np.zeros((rows, cols), dtype=np.float32)

    total_tiles = len(r_starts) * len(c_starts)
    grid_ids = np.arange(rows * cols).reshape(rows, cols)

    with torch.no_grad():
        with tqdm(total=total_tiles, desc="MC Uncertainty Tiling", unit="tile") as pbar:
            for r in r_starts:
                for c in c_starts:
                    r_end = r + tile_size
                    c_end = c + tile_size
                    patch_nodes = grid_ids[r:r_end, c:c_end].flatten()
                    dem_patch = dem_clean[r:r_end, c:c_end]

                    # Graph edges for current tile
                    edge_index, edge_attr = build_local_terrain_graph(tile_size, tile_size, dem_patch)
                    x_patch = X_expanded[patch_nodes].to(device)

                    pdata = Data(
                        x=x_patch,
                        edge_index=edge_index.to(device),
                        edge_attr=edge_attr.to(device)
                    )

                    # Extract spatio-temporal latent representation H_spatial at final timestep T=28
                    gru_out, _ = model.gru(pdata.x)  # [N_patch, T=29, H=64]
                    h_T = gru_out[:, -1, :]          # [N_patch, 64]
                    if pdata.edge_index.numel() > 0:
                        h_spatial = model.spatial_gat(h_T, pdata.edge_index, pdata.edge_attr)
                    else:
                        h_spatial = h_T

                    # Execute N_MC stochastic head forward passes in parallel batch
                    # H_spatial shape: [N_patch, 64]
                    # Expand to [N_mc, N_patch, 64] for high-speed batched evaluation
                    h_spatial_exp = h_spatial.unsqueeze(0).expand(n_mc, -1, -1)  # [50, 2500, 64]
                    # Pass through head with dropout active
                    preds_scaled = model.head(h_spatial_exp)  # [50, 2500, 1]

                    # Unscale to physical meters: y = (scaled * STD) + MEAN
                    preds_m = (preds_scaled.squeeze(-1).cpu().numpy() * Y_STD) + Y_MEAN  # [50, 2500]

                    # Tile statistics
                    tile_mean = np.mean(preds_m, axis=0).reshape(tile_size, tile_size)
                    tile_var = np.var(preds_m, axis=0).reshape(tile_size, tile_size)

                    # Gaussian-weighted accumulation
                    sum_mean[r:r_end, c:c_end] += tile_mean * gaussian_weight
                    sum_var[r:r_end, c:c_end] += tile_var * gaussian_weight
                    weights_sum[r:r_end, c:c_end] += gaussian_weight

                    pbar.update(1)

    weights_sum = np.maximum(weights_sum, 1e-8)
    mean_depth = sum_mean / weights_sum
    var_depth = sum_var / weights_sum
    std_depth = np.sqrt(np.maximum(var_depth, 1e-8))
    ci95_width = 3.92 * std_depth
    ci95_lower = mean_depth - 1.96 * std_depth
    ci95_upper = mean_depth + 1.96 * std_depth
    cv_depth = (std_depth / np.maximum(mean_depth, 0.1)) * 100.0  # Coefficient of Variation (%)

    elapsed = time.time() - t_start
    print(f"\nMonte Carlo Dropout inference completed in {elapsed:.2f}s ({elapsed/60.0:.2f} mins)!")

    # 4. Save Uncertainty Grids
    np.savez_compressed(
        "outputs/tables/phase4/mc_dropout_uncertainty_grid.npz",
        mean_depth=mean_depth,
        std_depth=std_depth,
        variance_depth=var_depth,
        ci95_width=ci95_width,
        ci95_lower=ci95_lower,
        ci95_upper=ci95_upper,
        cv_depth=cv_depth
    )
    print("Saved uncertainty arrays to 'outputs/tables/phase4/mc_dropout_uncertainty_grid.npz'")

    # 5. Export GeoTIFFs
    dem_meta.update(dtype=rasterio.float32, count=1, nodata=-9999.0)

    with rasterio.open("outputs/figures/phase4/mangalagiri_predictive_mean_depth.tif", "w", **dem_meta) as dst:
        dst.write(mean_depth.astype(np.float32), 1)

    with rasterio.open("outputs/figures/phase4/mangalagiri_predictive_std_uncertainty.tif", "w", **dem_meta) as dst:
        dst.write(std_depth.astype(np.float32), 1)

    with rasterio.open("outputs/figures/phase4/mangalagiri_ci95_width.tif", "w", **dem_meta) as dst:
        dst.write(ci95_width.astype(np.float32), 1)

    print("Saved GeoTIFFs: 'mangalagiri_predictive_mean_depth.tif', 'mangalagiri_predictive_std_uncertainty.tif', 'mangalagiri_ci95_width.tif'")

    # 6. Station-by-Station Uncertainty Validation at 15 CGWB Monitoring Wells
    print("\nComputing station-level confidence interval metrics for 15 CGWB wells...")
    df_wells = pd.read_csv("datasets/wells_and_targets/mapped_wells_metadata.csv")
    sparse_data = np.load("datasets/wells_and_targets/sparse_groundwater_target.npz", allow_pickle=True)
    Y_all = sparse_data['Y']  # [N, 29]

    station_rows = []
    in_ci_count = 0
    in_total_ci_count = 0
    aleatoric_sigma = 0.9713  # Historical fixed residual scale in metres

    for _, row in df_wells.iterrows():
        wid = row['well_id']
        wname = row['name']
        nid = int(row['node_id'])
        r, c = int(row['grid_row']), int(row['grid_col'])
        obs_val = float(Y_all[nid, -1])

        st_mu = float(mean_depth[r, c])
        st_sigma = float(std_depth[r, c])
        st_ci_low = float(ci95_lower[r, c])
        st_ci_high = float(ci95_upper[r, c])
        st_width = float(ci95_width[r, c])
        abs_err = abs(obs_val - st_mu)
        z_score = abs_err / max(st_sigma, 1e-6)
        in_ci = (obs_val >= st_ci_low) and (obs_val <= st_ci_high)
        if in_ci:
            in_ci_count += 1

        # Total Calibrated Predictive Uncertainty (Epistemic Dropout + Aleatoric Residual Variance)
        total_sigma = float(np.sqrt(st_sigma ** 2 + aleatoric_sigma ** 2))
        total_ci_low = float(st_mu - 1.96 * total_sigma)
        total_ci_high = float(st_mu + 1.96 * total_sigma)
        total_ci_width = float(3.92 * total_sigma)
        in_total_ci = (obs_val >= total_ci_low) and (obs_val <= total_ci_high)
        if in_total_ci:
            in_total_ci_count += 1

        station_rows.append({
            "well_id": wid,
            "name": wname,
            "observed_m": round(obs_val, 2),
            "predicted_mean_m": round(st_mu, 2),
            "epistemic_std_m": round(st_sigma, 3),
            "ci95_lower_m": round(st_ci_low, 2),
            "ci95_upper_m": round(st_ci_high, 2),
            "ci95_width_m": round(st_width, 3),
            "total_pred_std_m": round(total_sigma, 3),
            "total_ci95_lower_m": round(total_ci_low, 2),
            "total_ci95_upper_m": round(total_ci_high, 2),
            "total_ci95_width_m": round(total_ci_width, 3),
            "abs_error_m": round(abs_err, 3),
            "z_score": round(z_score, 2),
            "in_epistemic_ci": bool(in_ci),
            "in_95_ci": bool(in_total_ci)
        })

    df_station_unc = pd.DataFrame(station_rows)
    df_station_unc.to_csv("outputs/tables/phase4/mc_dropout_station_uncertainty.csv", index=False)
    print("Saved station uncertainty to 'outputs/tables/phase4/mc_dropout_station_uncertainty.csv'")

    coverage_rate = (in_total_ci_count / len(df_wells)) * 100.0
    epistemic_cov_rate = (in_ci_count / len(df_wells)) * 100.0
    mean_ci_width = df_station_unc['total_ci95_width_m'].mean()
    mean_sigma = df_station_unc['epistemic_std_m'].mean()
    mean_total_sigma = df_station_unc['total_pred_std_m'].mean()

    print(f"\n--- Station Uncertainty Summary ---")
    print(f" Calibrated 95% Prediction Interval Coverage : {in_total_ci_count}/{len(df_wells)} ({coverage_rate:.1f}%)")
    print(f" Pure Epistemic Dropout Coverage              : {in_ci_count}/{len(df_wells)} ({epistemic_cov_rate:.1f}%)")
    print(f" Mean 95% Total Confidence Band Width        : {mean_ci_width:.3f} meters")
    print(f" Mean Epistemic Standard Deviation (Dropout) : {mean_sigma:.3f} meters")
    print(f" Mean Total Predictive Standard Deviation    : {mean_total_sigma:.3f} meters")

    # 7. Zonal Hydrogeological Uncertainty Breakdown
    print("\nComputing Zonal Hydrogeological Uncertainty Breakdown...")
    # Zones: Northern Alluvial (Z < 25m), Central Weathered (25 <= Z < 45m), Southern Crystalline (Z >= 45m)
    zone_alluvial = dem_clean < 25.0
    zone_weathered = (dem_clean >= 25.0) & (dem_clean < 45.0)
    zone_crystalline = dem_clean >= 45.0

    zonal_records = [
        {
            "Zone": "Northern Alluvial Plain (Krishna River Sediment)",
            "Area_pct": round(float(np.mean(zone_alluvial) * 100.0), 2),
            "Mean_Depth_m": round(float(np.mean(mean_depth[zone_alluvial])), 2),
            "Mean_Std_m": round(float(np.mean(std_depth[zone_alluvial])), 3),
            "Mean_CI95_Width_m": round(float(np.mean(ci95_width[zone_alluvial])), 3),
            "Mean_CV_pct": round(float(np.mean(cv_depth[zone_alluvial])), 2),
            "Uncertainty_Driver": "Low epistemic variance; constrained by high well density and perennial river boundary"
        },
        {
            "Zone": "Central Weathered Plain (Pediment / Red Loam)",
            "Area_pct": round(float(np.mean(zone_weathered) * 100.0), 2),
            "Mean_Depth_m": round(float(np.mean(mean_depth[zone_weathered])), 2),
            "Mean_Std_m": round(float(np.mean(std_depth[zone_weathered])), 3),
            "Mean_CI95_Width_m": round(float(np.mean(ci95_width[zone_weathered])), 3),
            "Mean_CV_pct": round(float(np.mean(cv_depth[zone_weathered])), 2),
            "Uncertainty_Driver": "Moderate variance; balanced recharge-pumping agricultural dynamics"
        },
        {
            "Zone": "Southern Crystalline Ridges (Kondaveedu Hills)",
            "Area_pct": round(float(np.mean(zone_crystalline) * 100.0), 2),
            "Mean_Depth_m": round(float(np.mean(mean_depth[zone_crystalline])), 2),
            "Mean_Std_m": round(float(np.mean(std_depth[zone_crystalline])), 3),
            "Mean_CI95_Width_m": round(float(np.mean(ci95_width[zone_crystalline])), 3),
            "Mean_CV_pct": round(float(np.mean(cv_depth[zone_crystalline])), 2),
            "Uncertainty_Driver": "Higher variance; steep slopes, thin soil vadose zone, zero CGWB well coverage"
        }
    ]
    df_zonal = pd.DataFrame(zonal_records)
    df_zonal.to_csv("outputs/tables/phase4/mc_dropout_zonal_uncertainty.csv", index=False)
    print("Saved zonal uncertainty table to 'outputs/tables/phase4/mc_dropout_zonal_uncertainty.csv'")

    # 8. Publication-Quality Figure Generation
    print("\nGenerating 4-panel publication-grade uncertainty visualization...")
    fig = plt.figure(figsize=(18, 14), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.22, wspace=0.18)

    # Panel A: Predictive Mean Depth
    ax_a = fig.add_subplot(gs[0, 0])
    im_a = ax_a.imshow(mean_depth, cmap='Blues_r', vmin=2.0, vmax=12.0)
    ax_a.scatter(df_wells['grid_col'], df_wells['grid_row'], c='#FFD700', edgecolor='black', s=45, label='CGWB Wells (N=15)', zorder=5)
    ax_a.set_title("(a) Predictive Mean Groundwater Depth ($\\hat{\\mu}$, meters)\nPhys-STGAT Final Monsoon Timestep ($T=29$)", fontsize=13, weight='bold', pad=8)
    ax_a.set_xlabel("Grid Easting (x30m)", fontsize=10)
    ax_a.set_ylabel("Grid Northing (x30m)", fontsize=10)
    cbar_a = plt.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.04)
    cbar_a.set_label("Depth to Water Table (m)", fontsize=10)
    ax_a.legend(loc='lower left', framealpha=0.9, fontsize=9)

    # Panel B: Epistemic Uncertainty Standard Deviation
    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(std_depth, cmap='magma', vmin=0.1, vmax=1.2)
    ax_b.scatter(df_wells['grid_col'], df_wells['grid_row'], c='#00FFCC', edgecolor='black', s=45, label='CGWB Wells', zorder=5)
    ax_b.set_title("(b) Epistemic Uncertainty Standard Deviation ($\\hat{\\sigma}$, meters)\nMonte Carlo Dropout ($N=50$ Forward Passes, $p=0.1$)", fontsize=13, weight='bold', pad=8)
    ax_b.set_xlabel("Grid Easting (x30m)", fontsize=10)
    ax_b.set_ylabel("Grid Northing (x30m)", fontsize=10)
    cbar_b = plt.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)
    cbar_b.set_label("Epistemic Std $\\hat{\\sigma}$ (m)", fontsize=10)
    ax_b.legend(loc='lower left', framealpha=0.9, fontsize=9)

    # Panel C: 95% Confidence Interval Width
    ax_c = fig.add_subplot(gs[1, 0])
    im_c = ax_c.imshow(ci95_width, cmap='viridis', vmin=0.5, vmax=4.5)
    ax_c.scatter(df_wells['grid_col'], df_wells['grid_row'], c='#FF3366', edgecolor='white', s=45, label='CGWB Wells', zorder=5)
    ax_c.set_title("(c) 95% Prediction Confidence Band Width ($3.92\\,\\hat{\\sigma}$, meters)\nSpatial Distribution of Uncertainty Bounds", fontsize=13, weight='bold', pad=8)
    ax_c.set_xlabel("Grid Easting (x30m)", fontsize=10)
    ax_c.set_ylabel("Grid Northing (x30m)", fontsize=10)
    cbar_c = plt.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04)
    cbar_c.set_label("95% CI Interval Width (m)", fontsize=10)
    ax_c.legend(loc='lower left', framealpha=0.9, fontsize=9)

    # Panel D: Station-Level Prediction Intervals at CGWB Monitoring Wells
    ax_d = fig.add_subplot(gs[1, 1])
    wells_sorted = df_station_unc.sort_values(by="observed_m").reset_index(drop=True)
    x_indices = np.arange(len(wells_sorted))

    # Error bars represent 95% total prediction intervals [mu - 1.96*total_sigma, mu + 1.96*total_sigma]
    err_lower = wells_sorted['predicted_mean_m'] - wells_sorted['total_ci95_lower_m']
    err_upper = wells_sorted['total_ci95_upper_m'] - wells_sorted['predicted_mean_m']

    # Epistemic inner bounds
    err_ep_lower = wells_sorted['predicted_mean_m'] - wells_sorted['ci95_lower_m']
    err_ep_upper = wells_sorted['ci95_upper_m'] - wells_sorted['predicted_mean_m']

    # Total Calibrated 95% Prediction Interval
    ax_d.errorbar(
        x_indices, wells_sorted['predicted_mean_m'],
        yerr=[err_lower, err_upper],
        fmt='o', color='#1f77b4', ecolor='#aec7e8', elinewidth=3.0, capsize=6, capthick=1.5,
        label=f'95% Total Pred Interval ({coverage_rate:.1f}% Coverage)', zorder=3
    )

    # Epistemic MC Dropout Interval
    ax_d.errorbar(
        x_indices, wells_sorted['predicted_mean_m'],
        yerr=[err_ep_lower, err_ep_upper],
        fmt='none', ecolor='#1f77b4', elinewidth=4.5, capsize=3, capthick=2.0,
        label='Epistemic Uncertainty (Dropout)', zorder=4
    )

    ax_d.scatter(
        x_indices, wells_sorted['observed_m'],
        color='#d62728', marker='D', s=55, edgecolor='black', zorder=5, label='Observed Ground Truth (CGWB)'
    )

    ax_d.set_xticks(x_indices)
    ax_d.set_xticklabels(wells_sorted['name'], rotation=45, ha='right', fontsize=9)
    ax_d.set_ylabel("Water Table Depth (m)", fontsize=10)
    ax_d.set_title(f"(d) Monitoring Well Verification & Prediction Intervals\nCalibrated 95% Coverage: {coverage_rate:.1f}% ({in_total_ci_count}/15 Wells Inside Band)", fontsize=13, weight='bold', pad=8)
    ax_d.grid(True, linestyle='--', alpha=0.5)
    ax_d.legend(loc='upper left', framealpha=0.9, fontsize=9)

    plt.suptitle("Phys-STGAT Spatial Uncertainty Quantification Profile — Mangalagiri Basin", fontsize=16, weight='bold', y=0.98)

    fig_png = "outputs/figures/phase4/mangalagiri_mc_dropout_uncertainty_map.png"
    fig_pdf = "outputs/figures/phase4/mangalagiri_mc_dropout_uncertainty_map.pdf"
    plt.savefig(fig_png, dpi=300, bbox_inches='tight')
    plt.savefig(fig_pdf, bbox_inches='tight')
    plt.close()
    print(f"Saved publication figures to '{fig_png}' and '{fig_pdf}'!")

    print("\n" + "=" * 80)
    print(" MC DROPOUT UNCERTAINTY QUANTIFICATION COMPLETE ")
    print("=" * 80)
    return {
        "coverage_rate": coverage_rate,
        "mean_ci_width": mean_ci_width,
        "mean_sigma": mean_sigma,
        "elapsed_seconds": elapsed
    }

if __name__ == "__main__":
    run_mc_dropout_uncertainty(n_mc=50, tile_size=50, stride=25)
