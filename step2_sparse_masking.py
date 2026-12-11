"""
Step 2: Sparse Supervision Masking for Mangalagiri Phys-STGAT
Maps groundwater monitoring well coordinates onto the 740x714 DEM grid (N = 528,360 nodes),
constructs sparse target matrix Y_obs and binary supervision mask M_obs.
"""

import os
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
import torch

def build_sparse_supervision():
    # 1. Load DEM Raster Metadata
    os.makedirs("datasets/wells_and_targets", exist_ok=True)
    dem_path = "datasets/rasters/real_mangalagiri_dem_30m.tif"
    with rasterio.open(dem_path) as src:
        dem_data = src.read(1)
        transform = src.transform
        rows, cols = dem_data.shape
        bounds = src.bounds
        crs = src.crs

    num_nodes = rows * cols
    print(f"Grid dimensions: {rows} rows x {cols} cols = {num_nodes:,} nodes")
    print(f"Raster CRS: {crs}")
    print(f"Bounding Box: Left={bounds.left:.1f}, Bottom={bounds.bottom:.1f}, Right={bounds.right:.1f}, Top={bounds.top:.1f}")

    # 2. Coordinate Transformer: WGS84 (EPSG:4326) -> UTM 44N (EPSG:32644)
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    # 3. Load Well Observations
    df_wells = pd.read_csv("datasets/wells_and_targets/groundwater_wells_mangalagiri.csv")
    unique_wells = df_wells.drop_duplicates(subset=['well_id']).copy()

    # 4. Map Well Coordinates to Grid Cells (r, c) and 1D Node IDs
    mapped_wells = []
    for _, row in unique_wells.iterrows():
        lon, lat = row['longitude'], row['latitude']
        # Project to UTM
        utm_x, utm_y = transformer.transform(lon, lat)

        # Invert affine transform: (utm_x, utm_y) -> (col, row)
        c, r = ~transform * (utm_x, utm_y)
        r, c = int(round(r)), int(round(c))

        in_bounds = (0 <= r < rows) and (0 <= c < cols)
        node_id = r * cols + c if in_bounds else -1

        mapped_wells.append({
            "well_id": row['well_id'],
            "name": row['station_name'],
            "lat": lat,
            "lon": lon,
            "utm_x": utm_x,
            "utm_y": utm_y,
            "grid_row": r,
            "grid_col": c,
            "node_id": node_id,
            "in_bounds": in_bounds,
            "elevation_dem_m": float(dem_data[r, c]) if in_bounds else np.nan
        })

    df_mapped = pd.DataFrame(mapped_wells)
    print("\n--- Well to Grid Node Mapping Summary ---")
    print(df_mapped[["well_id", "name", "grid_row", "grid_col", "node_id", "elevation_dem_m", "in_bounds"]])

    assert df_mapped['in_bounds'].all(), "Error: Some well locations fall outside the DEM bounding box!"

    # 5. Construct Sparse Target Tensor Y [N, T] and Mask Tensor M [N, T]
    # Identify unique dates / timesteps
    dates = sorted(df_wells['date'].unique())
    date_to_idx = {d: i for i, d in enumerate(dates)}
    T = len(dates)

    # Sparse observation matrices
    # Initialize target with 0.0 (or NaN) and mask with 0.0
    Y_sparse = np.zeros((num_nodes, T), dtype=np.float32)
    M_sparse = np.zeros((num_nodes, T), dtype=np.float32)

    # Lookup node_id by well_id
    well_node_map = dict(zip(df_mapped['well_id'], df_mapped['node_id']))

    for _, row in df_wells.iterrows():
        w_id = row['well_id']
        node = well_node_map[w_id]
        t = date_to_idx[row['date']]
        depth = row['depth_to_water_m']

        Y_sparse[node, t] = depth
        M_sparse[node, t] = 1.0  # Observed

    # Convert to PyTorch Tensors
    Y_tensor = torch.tensor(Y_sparse, dtype=torch.float32)
    M_tensor = torch.tensor(M_sparse, dtype=torch.float32)

    print(f"\nSparse Tensor Construction Complete:")
    print(f"Target Tensor Y Shape: {Y_tensor.shape}")
    print(f"Mask Tensor M Shape:   {M_tensor.shape}")
    print(f"Total Supervised Cells: {int(M_tensor[:, -1].sum().item())} wells per timestep")
    print(f"Sparsity: {100.0 * (1.0 - M_tensor.sum().item() / (num_nodes * T)):.4f}% unobserved nodes")

    # 6. Save Sparse Ground Truth for Training
    np.savez_compressed(
        "datasets/wells_and_targets/sparse_groundwater_target.npz",
        Y=Y_sparse,
        M=M_sparse,
        well_nodes=df_mapped['node_id'].values,
        well_names=df_mapped['name'].values
    )
    df_mapped.to_csv("datasets/wells_and_targets/mapped_wells_metadata.csv", index=False)
    print("Saved sparse dataset: sparse_groundwater_target.npz & mapped_wells_metadata.csv")

    # 7. Verification of Sparse Loss Function
    # Demonstrate how loss is calculated during training
    # Fake prediction: say model predicts 7.5 everywhere
    y_pred_dummy = torch.full_like(Y_tensor, 7.5)

    # Sparse Loss computation
    active_loss = ((y_pred_dummy - Y_tensor) ** 2) * M_tensor
    sparse_mse = active_loss.sum() / (M_tensor.sum() + 1e-8)
    print(f"\nVerification: Sparse MSE Loss on Real Observations = {sparse_mse.item():.4f} m^2")
    print(f"Verification: Sparse RMSE = {np.sqrt(sparse_mse.item()):.4f} m")

if __name__ == "__main__":
    build_sparse_supervision()
