"""
===================================================================================
Phase 4: Spatial SHAP Explainability & Feature Attribution for Phys-STGAT
===================================================================================
Applies shap.GradientExplainer to quantify:
1. Global feature attributions across all 13 hydrometeorological and topographic features.
2. Directional feature impacts via Global SHAP Beeswarm Plot.
3. Dynamic temporal delay and lag attribution of monsoon rainfall.
4. Spatial SHAP heatmaps revealing geographical heterogeneity in driver importance.
5. Zonal attribution comparison (Recharge Hills vs. Lowland Floodplains).
6. Station-level feature attributions for 15 CGWB monitoring wells.
===================================================================================
"""

import os
import time
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import shap
from scipy.interpolate import griddata

from ablation_models import PhysSTGAT_Model

# Publication Style Configuration
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

FEATURE_NAMES = [
    "Precipitation (P)",
    "Evapotranspiration (ET)",
    "Air Temperature (T_air)",
    "Elevation (DEM)",
    "Slope",
    "Aspect",
    "Curvature",
    "Topographic Wetness Index (TWI)",
    "SAR-VV Backscatter",
    "SAR-VH Backscatter",
    "NDVI (Vegetation)",
    "NDWI (Moisture)",
    "Hydraulic Conductivity (Ks)"
]

FEATURE_CATEGORIES = {
    "Precipitation (P)": "Dynamic Climate",
    "Evapotranspiration (ET)": "Dynamic Climate",
    "Air Temperature (T_air)": "Dynamic Climate",
    "Elevation (DEM)": "Static Topography",
    "Slope": "Static Topography",
    "Aspect": "Static Topography",
    "Curvature": "Static Topography",
    "Topographic Wetness Index (TWI)": "Static Topography",
    "SAR-VV Backscatter": "Soil & Surface",
    "SAR-VH Backscatter": "Soil & Surface",
    "NDVI (Vegetation)": "Soil & Surface",
    "NDWI (Moisture)": "Soil & Surface",
    "Hydraulic Conductivity (Ks)": "Soil & Surface"
}

CATEGORY_COLORS = {
    "Dynamic Climate": "#2b83ba",
    "Static Topography": "#d7191c",
    "Soil & Surface": "#fdae61"
}

class PhysSTGAT_SequenceWrapper(nn.Module):
    """
    Wrapper mapping input node sequence tensor [B, T=29, F=13] to predicted depth [B, 1].
    Allows shap.GradientExplainer to compute exact gradients w.r.t. all input features and timesteps.
    """
    def __init__(self, model: PhysSTGAT_Model):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, T, F]
        gru_out, _ = self.model.gru(x)  # [B, T, 64]
        h_final = gru_out[:, -1, :]      # [B, 64]
        out = self.model.head(h_final)   # [B, 1]
        return out

def run_explainability_shap(n_bg: int = 80, n_eval: int = 300):
    print("=" * 80)
    print(" PHASE 4: SPATIAL SHAP FEATURE ATTRIBUTION & MODEL EXPLAINABILITY ")
    print("=" * 80)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Background Samples: {n_bg} | Evaluation Samples: {n_eval}")

    os.makedirs("outputs/figures/phase4", exist_ok=True)
    os.makedirs("outputs/tables/phase4", exist_ok=True)

    # 1. Load DEM, Coordinates & Well Metadata
    with rasterio.open("datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        dem = src.read(1)
        rows, cols = dem.shape
        dem_clean = np.where(dem < -999, np.nanmin(dem[dem > -999]), dem)

    df_wells = pd.read_csv("datasets/wells_and_targets/mapped_wells_metadata.csv")
    well_node_ids = set(df_wells['node_id'].values)

    # 2. Load Multi-Sensor Feature Tensor
    print("Loading multi-sensor features (expanded_features_X.pt)...")
    X_expanded = torch.load("datasets/tensors_and_params/expanded_features_X.pt")  # [N=528360, T=29, F=13]
    num_nodes, T_len, num_feats = X_expanded.shape
    print(f"Feature Matrix: {num_nodes:,} nodes x {T_len} timesteps x {num_feats} channels")

    # 3. Stratified Hydrogeological Sampling for Background and Evaluation
    print("\nStratified sampling across 3 hydrogeological zones + 15 CGWB wells...")
    dem_flat = dem_clean.flatten()

    # Identify indices of geological zones
    idx_alluvial = np.where(dem_flat < 25.0)[0]
    idx_weathered = np.where((dem_flat >= 25.0) & (dem_flat < 45.0))[0]
    idx_crystalline = np.where(dem_flat >= 45.0)[0]
    idx_wells = np.array(list(well_node_ids))

    np.random.seed(42)
    # Background dataset (representing spatial zones and pre-monsoon hydrological baseline)
    bg_alluvial = np.random.choice(idx_alluvial, size=n_bg // 3, replace=False)
    bg_weathered = np.random.choice(idx_weathered, size=n_bg // 3, replace=False)
    bg_crystalline = np.random.choice(idx_crystalline, size=n_bg - 2 * (n_bg // 3), replace=False)
    bg_indices = np.concatenate([bg_alluvial, bg_weathered, bg_crystalline])

    # 50% spatial background nodes + 50% pre-monsoon dry baseline counterfactuals
    bg_spatial = X_expanded[bg_indices].clone()
    bg_dry = bg_spatial.clone()
    bg_dry[:, :, 0] = -1.2  # Pre-monsoon dry rainfall baseline
    bg_dry[:, :, 1] = -0.6  # Baseline ET
    bg_dry[:, :, 2] = -0.5  # Baseline Air Temp
    bg_dry[:, :, 11] = -1.0 # Low moisture NDWI baseline

    half_bg = n_bg // 2
    X_bg = torch.cat([bg_spatial[:half_bg], bg_dry[:n_bg - half_bg]], dim=0).to(device)

    # Evaluation dataset
    n_eval_zone = (n_eval - len(idx_wells)) // 3
    eval_alluvial = np.random.choice(idx_alluvial, size=n_eval_zone, replace=False)
    eval_weathered = np.random.choice(idx_weathered, size=n_eval_zone, replace=False)
    eval_crystalline = np.random.choice(idx_crystalline, size=n_eval - len(idx_wells) - 2 * n_eval_zone, replace=False)
    eval_indices = np.concatenate([idx_wells, eval_alluvial, eval_weathered, eval_crystalline])
    X_eval = X_expanded[eval_indices].to(device)

    eval_node_rows = eval_indices // cols
    eval_node_cols = eval_indices % cols
    eval_node_elev = dem_flat[eval_indices]

    # Assign zone labels
    eval_zones = []
    for elev in eval_node_elev:
        if elev < 25.0:
            eval_zones.append("Northern Alluvial Plain")
        elif elev < 45.0:
            eval_zones.append("Central Weathered Plain")
        else:
            eval_zones.append("Southern Crystalline Ridges")
    eval_zones = np.array(eval_zones)

    print(f"Sampled {len(bg_indices)} background reference nodes and {len(eval_indices)} evaluation nodes.")

    # 4. Load Model & Initialize SHAP GradientExplainer
    print("\nInitializing Phys-STGAT sequence wrapper and GradientExplainer...")
    model_raw = PhysSTGAT_Model(in_features=13, hidden_dim=64, out_dim=1, heads=8, is_anisotropic=True).to(device)
    model_raw.load_state_dict(torch.load("phys_stgat_sota.pt", map_location=device))
    model_raw.eval()

    wrapper = PhysSTGAT_SequenceWrapper(model_raw)

    t0 = time.time()
    explainer = shap.GradientExplainer(wrapper, X_bg)
    print("Computing SHAP values for evaluation nodes...")
    shap_out = explainer.shap_values(X_eval, rseed=42)

    # shap_out is [N_eval, T=29, F=13, 1] or [N_eval, T=29, F=13]
    if isinstance(shap_out, list):
        shap_vals = np.array(shap_out[0])
    else:
        shap_vals = np.array(shap_out)
    if shap_vals.ndim == 4:
        shap_vals = shap_vals.squeeze(-1)

    elapsed = time.time() - t0
    print(f"SHAP gradient attribution complete in {elapsed:.2f}s! Shape: {shap_vals.shape}")

    # Scale SHAP values to physical meters (multiply by Y_STD = 2.14)
    Y_STD = 2.14
    shap_vals_m = shap_vals * Y_STD  # [N_eval, T=29, F=13] in meters

    # Sum across temporal dimension T=29 to get total feature attribution per node
    # shap_node_feat: [N_eval, F=13]
    shap_node_feat = np.sum(shap_vals_m, axis=1)

    # Average feature values across time for visualization: [N_eval, F=13]
    X_eval_np = X_eval.cpu().numpy()
    feat_mean_val = np.mean(X_eval_np, axis=1)

    # 5. Global Feature Importance Calculation
    mean_abs_shap = np.mean(np.abs(shap_node_feat), axis=0)  # [13]
    std_abs_shap = np.std(np.abs(shap_node_feat), axis=0)
    total_importance = np.sum(mean_abs_shap)
    pct_importance = (mean_abs_shap / total_importance) * 100.0

    df_importance = pd.DataFrame({
        "Rank": np.argsort(-mean_abs_shap) + 1,
        "Feature": np.array(FEATURE_NAMES)[np.argsort(-mean_abs_shap)],
        "Category": [FEATURE_CATEGORIES[f] for f in np.array(FEATURE_NAMES)[np.argsort(-mean_abs_shap)]],
        "Mean_Abs_SHAP_m": np.sort(mean_abs_shap)[::-1],
        "Std_SHAP_m": std_abs_shap[np.argsort(-mean_abs_shap)],
        "Importance_pct": pct_importance[np.argsort(-mean_abs_shap)]
    })
    df_importance['Rank'] = np.arange(1, len(FEATURE_NAMES) + 1)
    df_importance.to_csv("outputs/tables/phase4/shap_global_feature_importance.csv", index=False)
    print("\nSaved global feature importance ranking to 'outputs/tables/phase4/shap_global_feature_importance.csv'")

    # 6. Hydrogeological Zonal Attribution Breakdown
    zonal_rows = []
    for zone_name in ["Northern Alluvial Plain", "Central Weathered Plain", "Southern Crystalline Ridges"]:
        z_mask = (eval_zones == zone_name)
        z_shap = np.mean(np.abs(shap_node_feat[z_mask]), axis=0)
        z_pct = (z_shap / np.sum(z_shap)) * 100.0

        row_dict = {"Hydrogeological_Zone": zone_name, "Sample_Count": int(np.sum(z_mask))}
        for i, fname in enumerate(FEATURE_NAMES):
            row_dict[f"{fname}_m"] = round(float(z_shap[i]), 4)
            row_dict[f"{fname}_pct"] = round(float(z_pct[i]), 2)
        zonal_rows.append(row_dict)

    df_zonal_shap = pd.DataFrame(zonal_rows)
    df_zonal_shap.to_csv("outputs/tables/phase4/shap_zone_attribution_summary.csv", index=False)
    print("Saved zonal attribution summary to 'outputs/tables/phase4/shap_zone_attribution_summary.csv'")

    # 7. Station-Level Feature Attributions for 15 CGWB Monitoring Wells
    station_shap_rows = []
    for i, wid in enumerate(idx_wells):
        w_meta = df_wells[df_wells['node_id'] == wid].iloc[0]
        elev_val = float(w_meta.get('elevation_dem_m', w_meta.get('elevation_m', 0.0)))
        st_row = {
            "well_id": w_meta['well_id'],
            "name": w_meta['name'],
            "lat": w_meta['lat'],
            "lon": w_meta['lon'],
            "elevation_m": round(elev_val, 1)
        }
        for f_idx, fname in enumerate(FEATURE_NAMES):
            st_row[f"SHAP_{fname}_m"] = round(float(shap_node_feat[i, f_idx]), 4)
        station_shap_rows.append(st_row)

    df_station_shap = pd.DataFrame(station_shap_rows)
    df_station_shap.to_csv("outputs/tables/phase4/shap_station_attributions.csv", index=False)
    print("Saved station attributions to 'outputs/tables/phase4/shap_station_attributions.csv'")

    # =========================================================================
    # 8. VISUALIZATION DELIVERABLES
    # =========================================================================
    print("\nGenerating publication figure deliverables...")

    # A. Global SHAP Summary Beeswarm Plot
    print("  -> (1) Global SHAP Summary Beeswarm Plot...")
    plt.figure(figsize=(12, 8), dpi=300)
    shap.summary_plot(
        shap_node_feat,
        feat_mean_val,
        feature_names=FEATURE_NAMES,
        show=False,
        plot_type="dot",
        color=plt.get_cmap("coolwarm"),
        alpha=0.85
    )
    plt.title("Phys-STGAT Global SHAP Attribution Summary (Mangalagiri Basin, $T=29$ Days)", fontsize=13, weight='bold', pad=12)
    plt.xlabel("SHAP Impact on Predicted Depth to Water Table (Meters)", fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/figures/phase4/shap_summary_beeswarm.png", dpi=300, bbox_inches='tight')
    plt.savefig("outputs/figures/phase4/shap_summary_beeswarm.pdf", bbox_inches='tight')
    plt.close()

    # B. Feature Importance Bar Chart by Category
    print("  -> (2) Feature Importance Ranked Bar Plot...")
    fig, ax = plt.subplots(figsize=(11, 7), dpi=300)
    df_sorted = df_importance.sort_values(by="Mean_Abs_SHAP_m", ascending=True)

    bar_colors = [CATEGORY_COLORS[cat] for cat in df_sorted['Category']]
    bars = ax.barh(df_sorted['Feature'], df_sorted['Mean_Abs_SHAP_m'], xerr=df_sorted['Std_SHAP_m'], color=bar_colors, capsize=4, edgecolor='black', alpha=0.85)

    for bar, pct in zip(bars, df_sorted['Importance_pct']):
        ax.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height()/2.0, f"{pct:.1f}%", va='center', ha='left', fontsize=9, weight='bold', color='#222222')

    # Legend for Categories
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=c, edgecolor='black', label=cat) for cat, c in CATEGORY_COLORS.items()]
    ax.legend(handles=legend_patches, loc='lower right', framealpha=0.9, fontsize=10, title="Driver Domain")

    ax.set_xlabel("Mean Absolute SHAP Value ($\\mathbb{E}[|\\phi_f|]$, Meters)", fontsize=11, weight='bold')
    ax.set_title("Phys-STGAT Hydrogeological Feature Attribution Hierarchy", fontsize=13, weight='bold', pad=10)
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/figures/phase4/shap_feature_importance_bar.png", dpi=300, bbox_inches='tight')
    plt.savefig("outputs/figures/phase4/shap_feature_importance_bar.pdf", bbox_inches='tight')
    plt.close()

    # C. Spatial SHAP Heatmaps (Top 4 Features: Elevation, Precipitation, TWI, Ks)
    print("  -> (3) Spatial SHAP Heatmaps for Top Drivers...")
    top_4_indices = [3, 0, 7, 12]  # DEM, Precip, TWI, Ks
    top_4_titles = [
        "Elevation (DEM) SHAP Impact",
        "Precipitation (P) SHAP Impact",
        "Topographic Wetness (TWI) SHAP Impact",
        "Hydraulic Conductivity (Ks) SHAP Impact"
    ]
    top_4_cmaps = ['RdBu_r', 'BrBG', 'PuOr_r', 'coolwarm']

    grid_r, grid_c = np.mgrid[0:rows:5, 0:cols:5]  # Downsampled spatial grid for smooth contouring
    points = np.column_stack([eval_node_rows, eval_node_cols])

    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=300)
    axes = axes.flatten()

    for idx, (f_i, title, cmap) in enumerate(zip(top_4_indices, top_4_titles, top_4_cmaps)):
        ax = axes[idx]
        vals = shap_node_feat[:, f_i]

        # Interpolate across basin grid using cubic spline
        grid_vals = griddata(points, vals, (grid_r, grid_c), method='cubic')
        # Fill edge NaNs with nearest neighbor
        grid_vals_nn = griddata(points, vals, (grid_r, grid_c), method='nearest')
        grid_vals = np.where(np.isnan(grid_vals), grid_vals_nn, grid_vals)

        vmax = np.percentile(np.abs(vals), 95)
        im = ax.imshow(grid_vals, cmap=cmap, vmin=-vmax, vmax=vmax, extent=[0, cols, rows, 0])
        ax.scatter(eval_node_cols, eval_node_rows, c=vals, cmap=cmap, vmin=-vmax, vmax=vmax, edgecolor='black', s=25, linewidth=0.5)
        ax.scatter(df_wells['grid_col'], df_wells['grid_row'], c='yellow', edgecolor='black', s=55, marker='*', label='CGWB Wells' if idx == 0 else "")

        ax.set_title(f"({chr(97+idx)}) {title} ($\\phi_{{f}}$, m)", fontsize=12, weight='bold')
        ax.set_xlabel("Grid Easting (x30m)", fontsize=9)
        ax.set_ylabel("Grid Northing (x30m)", fontsize=9)
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("SHAP Value (m)", fontsize=9)
        if idx == 0:
            ax.legend(loc='lower left', fontsize=9)

    plt.suptitle("Spatial Heterogeneity of Hydrogeological Feature Attributions — Mangalagiri Basin", fontsize=15, weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig("outputs/figures/phase4/spatial_shap_heatmaps.png", dpi=300, bbox_inches='tight')
    plt.savefig("outputs/figures/phase4/spatial_shap_heatmaps.pdf", bbox_inches='tight')
    plt.close()

    # D. Temporal Rainfall Lag Analysis
    print("  -> (4) Dynamic Rainfall Infiltration Lag Analysis...")
    # Daily precipitation SHAP attribution: mean across eval nodes for each day t in 0..28
    daily_precip_shap = np.mean(shap_vals_m[:, :, 0], axis=0)  # [29]
    climate = np.load("datasets/tensors_and_params/mangalagiri_climate_timeseries.npz")
    daily_precip_mm = climate['precip']

    fig, ax1 = plt.subplots(figsize=(12, 6), dpi=300)
    days = np.arange(1, 30)

    # Rainfall Hyetograph (Bars)
    color_bar = '#3182bd'
    ax1.bar(days, daily_precip_mm, color=color_bar, alpha=0.6, width=0.7, label='Daily Precipitation (GPM/IMD, mm)')
    ax1.set_xlabel("Monsoon Days (June 1 - 29, 2023)", fontsize=11, weight='bold')
    ax1.set_ylabel("Daily Precipitation (mm/day)", color=color_bar, fontsize=11, weight='bold')
    ax1.tick_params(axis='y', labelcolor=color_bar)
    ax1.set_xlim(0.5, 29.5)

    # SHAP Attribution Curve (Line)
    ax2 = ax1.twinx()
    color_line = '#e6550d'
    ax2.plot(days, daily_precip_shap, color=color_line, linewidth=2.8, marker='o', markersize=5, label='Daily Precipitation SHAP Attribution (m)')
    ax2.set_ylabel("SHAP Water-Table Response Impact (m)", color=color_line, fontsize=11, weight='bold')
    ax2.tick_params(axis='y', labelcolor=color_line)
    ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)

    plt.title("Dynamic Precipitation Infiltration Lag & Cumulative Water-Table Response", fontsize=13, weight='bold', pad=12)
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', framealpha=0.9, fontsize=10)

    plt.tight_layout()
    plt.savefig("outputs/figures/phase4/shap_temporal_precipitation_lag.png", dpi=300, bbox_inches='tight')
    plt.savefig("outputs/figures/phase4/shap_temporal_precipitation_lag.pdf", bbox_inches='tight')
    plt.close()

    # E. Zonal Attribution Comparison Bar Chart
    print("  -> (5) Zonal Hydrogeological Attribution Comparison...")
    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
    top_features_plot = ["Elevation (DEM)", "Precipitation (P)", "Topographic Wetness Index (TWI)", "Slope", "Hydraulic Conductivity (Ks)", "NDWI (Moisture)"]
    indices_top = [FEATURE_NAMES.index(f) for f in top_features_plot]

    x_bar = np.arange(len(top_features_plot))
    width = 0.25

    zone_names_list = ["Northern Alluvial Plain", "Central Weathered Plain", "Southern Crystalline Ridges"]
    zone_palette = ["#2ca25f", "#feb24c", "#e34a33"]

    for z_i, (z_name, z_col) in enumerate(zip(zone_names_list, zone_palette)):
        mask = (eval_zones == z_name)
        vals_z = np.mean(np.abs(shap_node_feat[mask]), axis=0)[indices_top]
        ax.bar(x_bar + (z_i - 1) * width, vals_z, width, label=z_name, color=z_col, edgecolor='black', alpha=0.85)

    ax.set_xticks(x_bar)
    ax.set_xticklabels(top_features_plot, rotation=15, ha='right', fontsize=10, weight='bold')
    ax.set_ylabel("Mean Absolute SHAP Value ($\\mathbb{E}[|\\phi_f|]$, m)", fontsize=11, weight='bold')
    ax.set_title("Hydrogeological Regime Feature Importance Disparities: Recharge Uplands vs. Lowland Floodplains", fontsize=13, weight='bold', pad=12)
    ax.legend(loc='upper right', framealpha=0.9, fontsize=10)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig("outputs/figures/phase4/shap_zonal_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig("outputs/figures/phase4/shap_zonal_comparison.pdf", bbox_inches='tight')
    plt.close()

    print("\n" + "=" * 80)
    print(" SPATIAL SHAP EXPLAINABILITY ANALYSIS COMPLETE ")
    print("=" * 80)
    return {
        "top_feature": df_importance.iloc[0]['Feature'],
        "top_feature_importance_pct": df_importance.iloc[0]['Importance_pct'],
        "total_evaluated_nodes": len(eval_indices)
    }

if __name__ == "__main__":
    run_explainability_shap(n_bg=80, n_eval=300)
