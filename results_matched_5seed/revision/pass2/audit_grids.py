"""Audit the archived water-balance and soil inputs without altering them."""
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter, sobel

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RUN = OUT.parents[1]
GRID = ROOT / "datasets/rasters"
TENSORS = ROOT / "datasets/tensors_and_params"

paths = [
    "spatial_benchmark/run.py", "spatial_benchmark/model.py",
    "results_matched_5seed/frozen_folds.json",
    "datasets/rasters/real_mangalagiri_dem_30m.tif",
    "datasets/rasters/real_mangalagiri_soilgrids.tif",
    "datasets/tensors_and_params/mangalagiri_hydro_params.npz",
    "datasets/tensors_and_params/mangalagiri_climate_timeseries.npz",
    "datasets/tensors_and_params/expanded_features_X.pt",
    "datasets/wells_and_targets/mapped_wells_metadata.csv",
    "datasets/wells_and_targets/sparse_groundwater_target.npz",
]
manifest = {path: digest for digest, path in
            (line.split(maxsplit=1) for line in (RUN / "inputs_and_code.sha256").read_text().splitlines())}
for path in paths:
    digest = hashlib.sha256()
    with (ROOT / path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    assert digest.hexdigest() == manifest[path], path

def stats(grid):
    assert np.isfinite(grid).all()
    return dict(mean=float(np.mean(grid, dtype=np.float64)),
                percentiles=dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                                     np.percentile(grid, [0, 5, 25, 50, 75, 95, 100]).tolist())))

def count(mask):
    return int(mask.sum())

with rasterio.open(GRID / "real_mangalagiri_dem_30m.tif") as src:
    dem = src.read(1)
with rasterio.open(GRID / "real_mangalagiri_soilgrids.tif") as src:
    nodata = src.nodata
    native = src.read()
    layers = {method.name: src.read(out_shape=(2, *dem.shape), resampling=method)
              for method in (Resampling.nearest, Resampling.bilinear)}
soil = {}
for name, raster in {"native": native, **layers}.items():
    sand, clay = raster
    high = (sand > 100) | (clay > 100)
    ks = .1 * np.exp(.05 * sand / 100 - .03 * clay / 100)
    soil[name] = dict(cells=sand.size, sand_gt100=count(sand > 100), clay_gt100=count(clay > 100),
                      either_gt100=count(high), both_255=count((sand == 255) & (clay == 255)),
                      either_255=count((sand == 255) | (clay == 255)),
                      either_declared_nodata=count((sand == nodata) | (clay == nodata)),
                      ks_gt100_m_per_day=count(ks > 100), ks_m_day=stats(ks),
                      ks_high_texture_m_day=stats(ks[high]))
sand, clay = layers["bilinear"]
dem_clean = np.where(dem < -999, np.nanmin(dem[dem > -999]), dem)
smoothed = gaussian_filter(dem_clean, sigma=1.0)
dx = sobel(smoothed, axis=1) / (8.0 * 30.0)
dy = sobel(smoothed, axis=0) / (8.0 * 30.0)
slope_norm = np.clip(np.sqrt(dx**2 + dy**2) / .15, 0, 1)
sy_unclipped = .02 + .22 * (sand / 100.) - .04 * (clay / 100.)
c_unclipped = .10 + .25 * slope_norm + .15 * (clay / 100.) - .10 * (sand / 100.)
with np.load(TENSORS / "mangalagiri_hydro_params.npz") as f:
    sy, c = f["sy"], f["c_runoff"]
np.testing.assert_array_equal(np.clip(sy_unclipped, .03, .28).astype(np.float32), sy)
np.testing.assert_array_equal(np.clip(c_unclipped, .05, .65).astype(np.float32), c)

def bounds(grid, lo, hi):
    return dict(lower=count(grid == lo), interior=count((grid > lo) & (grid < hi)),
                upper=count(grid == hi))

high = (sand > 100) | (clay > 100)
ks_feature = np.exp(.05 * sand / 100 - .03 * clay / 100) * .1
ks_feature = (ks_feature - ks_feature.mean()) / ks_feature.std()
x = torch.load(str(TENSORS / "expanded_features_X.pt"), mmap=True, map_location="cpu", weights_only=True)
actual = x[:, 0, 12].numpy()
max_feature_diff = float(np.abs(actual - ks_feature.ravel()).max())
assert max_feature_diff < 5e-7
for day in range(1, x.shape[1]):
    assert torch.equal(x[:, 0, 12], x[:, day, 12])
with np.load(TENSORS / "mangalagiri_climate_timeseries.npz", allow_pickle=True) as f:
    rain, et = f["precip"].sum() / 1000, f["et"].sum() / 1000
net = rain - et - rain * c
phi = np.clip(net, .005, .050)
assert phi.size == 528360
report = dict(cells=phi.size, precipitation_mm=float(rain * 1000), et_mm=float(et * 1000),
              net_mm=stats(net.astype(float) * 1000), phi_mm=stats(phi.astype(float) * 1000),
              phi_bounds=bounds(phi, .005, .050), soil_nodata=nodata, soil=soil,
              high_texture_cells=count(high), sy=stats(sy), runoff=stats(c),
              sy_bounds=bounds(sy, .03, .28), runoff_bounds=bounds(c, .05, .65),
              high_texture_sy_bounds=bounds(sy[high], .03, .28),
              high_texture_runoff_bounds=bounds(c[high], .05, .65),
              ks_feature_max_standardized_absolute_difference=max_feature_diff,
              verified_manifest_entries=paths)
(OUT / "grid_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
