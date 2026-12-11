"""
Step 3B: Topographic Derivatives Calculation and Full Feature Matrix Assembly (F = 13)
Computes slope, aspect, curvature, TWI from 30m DEM, resamples optical and SAR rasters,
and constructs the standardized spatio-temporal feature tensor X [N, T, F].
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import sobel, laplace, gaussian_filter
import torch

def compute_topographic_derivatives(dem, cell_size=30.0):
    """
    Computes physical terrain derivatives using standard Horn / Zevenbergen-Thorne formulas.
    """
    # Smooth slightly to remove high-frequency sensor noise
    dem_smooth = gaussian_filter(dem, sigma=1.0)

    # 1. Gradient in X (columns/easting) and Y (rows/northing)
    dz_dx = sobel(dem_smooth, axis=1) / (8.0 * cell_size)
    dz_dy = sobel(dem_smooth, axis=0) / (8.0 * cell_size)

    # 2. Slope gradient (rise / run)
    slope = np.sqrt(dz_dx**2 + dz_dy**2)
    slope_deg = np.arctan(slope) * (180.0 / np.pi)

    # 3. Aspect (direction of steepest descent in radians: -pi to pi)
    aspect = np.arctan2(-dz_dy, dz_dx)

    # 4. Profile Curvature (second derivative along gradient)
    d2z_dx2 = laplace(dem_smooth) / (cell_size**2)
    curvature = np.nan_to_num(d2z_dx2, nan=0.0)

    # 5. Topographic Wetness Index (TWI = ln(upslope_area / tan(beta)))
    # Approximate contributing area using slope accumulation proxy
    safe_slope = np.maximum(slope, 0.001)
    # Scaled local contributing area proxy (a proportional to 1 / (1 + slope))
    twi = np.log((cell_size * 2.0) / safe_slope)
    twi = np.clip(twi, a_min=0.0, a_max=20.0)

    return slope_deg, aspect, curvature, twi

def assemble_expanded_features():
    # 1. Load DEM (Reference Grid: 740 x 714)
    with rasterio.open("datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        dem = src.read(1)
        rows, cols = dem.shape
        dem_clean = np.where(dem < -999, np.nanmin(dem[dem > -999]), dem)

    num_nodes = rows * cols
    print(f"Raster Grid: {rows} x {cols} = {num_nodes:,} nodes")

    # 2. Compute Topographic Derivatives
    print("Computing terrain derivatives (Slope, Aspect, Curvature, TWI)...")
    slope_deg, aspect, curvature, twi = compute_topographic_derivatives(dem_clean, cell_size=30.0)

    # 3. Resample Remote Sensing Layers to DEM Grid
    print("Resampling Remote Sensing rasters to match DEM grid...")
    # Sentinel-1 SAR (Band 1: VV, Band 2: VH)
    with rasterio.open("datasets/rasters/real_mangalagiri_sentinel1_sar.tif") as src:
        sar_vv = src.read(1, out_shape=(rows, cols), resampling=Resampling.bilinear)
        sar_vh = src.read(2, out_shape=(rows, cols), resampling=Resampling.bilinear)

    # Sentinel-2 (Band 1: NDVI, Band 2: NDWI)
    with rasterio.open("datasets/rasters/real_mangalagiri_sentinel2_indices.tif") as src:
        ndvi = src.read(1, out_shape=(rows, cols), resampling=Resampling.bilinear)
        ndwi = src.read(2, out_shape=(rows, cols), resampling=Resampling.bilinear)

    # SoilGrids (Band 1: Sand %, Band 2: Clay %)
    with rasterio.open("datasets/rasters/real_mangalagiri_soilgrids.tif") as src:
        sand_pct = src.read(1, out_shape=(rows, cols), resampling=Resampling.bilinear)
        clay_pct = src.read(2, out_shape=(rows, cols), resampling=Resampling.bilinear)

    # Hydraulic Conductivity (Ks, m/day)
    ks_m_per_day = np.exp(0.05 * (sand_pct / 100.0) - 0.03 * (clay_pct / 100.0)) * 0.1

    # Clean NaNs
    def clean_arr(arr):
        return np.nan_to_num(arr, nan=np.nanmean(arr))

    dem_clean = clean_arr(dem_clean)
    slope_clean = clean_arr(slope_deg)
    aspect_clean = clean_arr(aspect)
    curv_clean = clean_arr(curvature)
    twi_clean = clean_arr(twi)
    sar_vv_clean = clean_arr(sar_vv)
    sar_vh_clean = clean_arr(sar_vh)
    ndvi_clean = clean_arr(ndvi)
    ndwi_clean = clean_arr(ndwi)
    ks_clean = clean_arr(ks_m_per_day)

    # 4. Load Dynamic Climate Data (P, ET, T_air)
    df_rain = pd.read_csv("datasets/meteorology/clean_mangalagiri_daily_rainfall.csv")
    df_era5 = pd.read_csv("datasets/meteorology/real_mangalagiri_era5_climate.csv")

    # Merge on date to ensure alignment
    df_climate = pd.merge(df_rain, df_era5, on='date', how='inner')
    T = len(df_climate)
    print(f"Dynamic Climate Timesteps: T = {T} days")
    print(df_climate[["date", "precip_mm_day", "et_mm_day", "temp_celsius"]].head())

    precip_seq = df_climate['precip_mm_day'].values.astype(np.float32)
    et_seq = df_climate['et_mm_day'].values.astype(np.float32)
    temp_seq = df_climate['temp_celsius'].values.astype(np.float32)

    # 5. Feature Normalization (Z-Score)
    def z_norm(arr):
        std = np.std(arr)
        return (arr - np.mean(arr)) / (std if std > 1e-6 else 1.0)

    # Static Feature Column Vectors [N, 1]
    dem_norm   = z_norm(dem_clean).flatten()[:, None]
    slope_norm = z_norm(slope_clean).flatten()[:, None]
    aspect_norm= z_norm(aspect_clean).flatten()[:, None]
    curv_norm  = z_norm(curv_clean).flatten()[:, None]
    twi_norm   = z_norm(twi_clean).flatten()[:, None]
    vv_norm    = z_norm(sar_vv_clean).flatten()[:, None]
    vh_norm    = z_norm(sar_vh_clean).flatten()[:, None]
    ndvi_norm  = z_norm(ndvi_clean).flatten()[:, None]
    ndwi_norm  = z_norm(ndwi_clean).flatten()[:, None]
    ks_norm    = z_norm(ks_clean).flatten()[:, None]

    # Combine Static Features [N, 10]
    X_static = np.hstack([
        dem_norm, slope_norm, aspect_norm, curv_norm, twi_norm,
        vv_norm, vh_norm, ndvi_norm, ndwi_norm, ks_norm
    ]) # 10 static channels

    # Dynamic Normalized Sequences
    precip_norm = z_norm(precip_seq)
    et_norm     = z_norm(et_seq)
    temp_norm   = z_norm(temp_seq)

    # 6. Assemble Full 3D Spatio-Temporal Tensor X [N, T, F] where F = 3 dynamic + 10 static = 13 features!
    print(f"\nAssembling 3D Feature Matrix [N={num_nodes}, T={T}, F=13]...")
    node_timesteps = []
    for t in range(T):
        # Broadcast dynamic values across all N nodes
        p_t = np.full((num_nodes, 1), precip_norm[t], dtype=np.float32)
        et_t = np.full((num_nodes, 1), et_norm[t], dtype=np.float32)
        temp_t = np.full((num_nodes, 1), temp_norm[t], dtype=np.float32)

        # Concat [N, 13]
        x_t = np.hstack([p_t, et_t, temp_t, X_static])
        node_timesteps.append(x_t)

    X_array = np.stack(node_timesteps, axis=1) # [N, T, 13]
    X_expanded_tensor = torch.tensor(X_array, dtype=torch.float32)

    print("Expanded Feature Tensor Shape:", X_expanded_tensor.shape)
    feature_names = [
        "Precipitation (P)", "Evapotranspiration (ET)", "Air Temperature (T_air)",
        "Elevation (DEM)", "Slope", "Aspect", "Curvature", "TWI",
        "SAR-VV", "SAR-VH", "NDVI", "NDWI", "Hydraulic Conductivity (Ks)"
    ]
    print("\nFeature Channels (F=13):")
    for i, name in enumerate(feature_names):
        print(f" Channel {i:02d}: {name}")

    # 7. Save Expanded Features to Disk
    os.makedirs("datasets/tensors_and_params", exist_ok=True)
    torch.save(X_expanded_tensor, "datasets/tensors_and_params/expanded_features_X.pt")
    np.savez_compressed("datasets/tensors_and_params/mangalagiri_climate_timeseries.npz",
                        dates=df_climate['date'].values,
                        precip=precip_seq,
                        et=et_seq,
                        temp=temp_seq)
    print("\nSuccessfully saved 'expanded_features_X.pt' and 'mangalagiri_climate_timeseries.npz'!")
    return X_expanded_tensor

if __name__ == "__main__":
    assemble_expanded_features()
