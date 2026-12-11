"""
Phase 2 - Step 1: Specific Yield (Sy) and Surface Runoff Mapping
Derives spatial Specific Yield (Sy) from SoilGrids texture pedotransfer functions
and topographic runoff coefficients C(x, y) across the Mangalagiri 30m grid.
"""

from pathlib import Path

import rasterio
from rasterio.enums import Resampling
import numpy as np
import matplotlib.pyplot as plt

def compute_specific_yield_and_runoff():
    print("--- Computing Specific Yield (Sy) and Topographic Runoff ---")

    # 1. Load DEM Grid as reference
    with rasterio.open("datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        dem = src.read(1)
        dem_transform = src.transform
        dem_crs = src.crs
        rows, cols = dem.shape
        dem_clean = np.where(dem < -999, np.nanmin(dem[dem > -999]), dem)

    print(f"Raster Grid: {rows} rows x {cols} cols (30m UTM 44N)")

    # 2. Load SoilGrids Sand & Clay fractions and resample to DEM grid
    with rasterio.open("datasets/rasters/real_mangalagiri_soilgrids.tif") as src:
        sand_pct = src.read(1, out_shape=(rows, cols), resampling=Resampling.bilinear)
        clay_pct = src.read(2, out_shape=(rows, cols), resampling=Resampling.bilinear)

    sand_pct = np.nan_to_num(sand_pct, nan=np.nanmean(sand_pct))
    clay_pct = np.nan_to_num(clay_pct, nan=np.nanmean(clay_pct))

    # 3. Pedotransfer Function for Specific Yield (Sy) (Johnson 1967 / Loheide et al. 2005)
    # Sand Sy ~ 0.20 - 0.25, Silt Sy ~ 0.08 - 0.12, Clay Sy ~ 0.02 - 0.05
    # Sy = 0.02 + 0.22 * (sand / 100) - 0.04 * (clay / 100)
    sy = 0.02 + 0.22 * (sand_pct / 100.0) - 0.04 * (clay_pct / 100.0)
    sy = np.clip(sy, a_min=0.03, a_max=0.28).astype(np.float32)

    print(f"Specific Yield (Sy) Range: [{sy.min():.3f}, {sy.max():.3f}] | Mean: {sy.mean():.3f}")

    # 4. Compute Topographic Runoff Coefficient C(x, y)
    # Runoff is governed by slope and soil permeability:
    # Steep slopes + high clay -> high runoff (C ~ 0.4 - 0.6)
    # Flat floodplains + high sand -> low runoff, high infiltration (C ~ 0.1 - 0.2)
    from scipy.ndimage import sobel, gaussian_filter
    dem_smooth = gaussian_filter(dem_clean, sigma=1.0)
    dz_dx = sobel(dem_smooth, axis=1) / (8.0 * 30.0)
    dz_dy = sobel(dem_smooth, axis=0) / (8.0 * 30.0)
    slope = np.sqrt(dz_dx**2 + dz_dy**2)
    slope_norm = np.clip(slope / 0.15, 0.0, 1.0) # Normalized up to 15% slope

    # Runoff coefficient formula
    c_runoff = 0.10 + (0.25 * slope_norm) + (0.15 * (clay_pct / 100.0)) - (0.10 * (sand_pct / 100.0))
    c_runoff = np.clip(c_runoff, a_min=0.05, a_max=0.65).astype(np.float32)

    print(f"Runoff Coefficient C Range: [{c_runoff.min():.3f}, {c_runoff.max():.3f}] | Mean: {c_runoff.mean():.3f}")

    # 5. Save GeoTIFFs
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

    sy_tif = "mangalagiri_specific_yield.tif"
    with rasterio.open(sy_tif, 'w', **meta) as dst:
        dst.write(sy, 1)
    print(f"Saved {sy_tif}")

    runoff_tif = "mangalagiri_runoff_coefficient.tif"
    with rasterio.open(runoff_tif, 'w', **meta) as dst:
        dst.write(c_runoff, 1)
    print(f"Saved {runoff_tif}")

    # 6. Save compressed arrays for fast PyTorch ingestion
    params_path = Path("datasets/tensors_and_params/mangalagiri_hydro_params.npz")
    params_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(params_path, sy=sy, c_runoff=c_runoff)
    print(f"Saved {params_path}")

    # 7. Diagnostic plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im1 = axes[0].imshow(sy, cmap='YlGn')
    axes[0].set_title('Specific Yield (Sy) Map (SoilGrids Pedotransfer)', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], label='Sy (fraction)')

    im2 = axes[1].imshow(c_runoff, cmap='Blues')
    axes[1].set_title('Topographic Runoff Coefficient C(x, y)', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], label='Runoff Coefficient C')

    plt.tight_layout()
    plt.savefig("mangalagiri_sy_runoff_maps.png", dpi=250)
    plt.close()
    print("Saved visualization: mangalagiri_sy_runoff_maps.png")

if __name__ == "__main__":
    compute_specific_yield_and_runoff()
