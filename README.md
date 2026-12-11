# Phys-STGAT Mangalagiri

This repository contains the core experiment from input preparation through Phys-STGAT training, basin-wide depth estimation, and water-table-fluctuation recharge mapping. It reproduces the workflow from the prepared input exports. Obtain the six input files separately from the original project dataset bundle before running it.

## Inputs

Copy these existing exports into the indicated directories.

| Directory | Files |
| --- | --- |
| `datasets/rasters/` | `real_mangalagiri_dem_30m.tif`, `real_mangalagiri_sentinel1_sar.tif`, `real_mangalagiri_sentinel2_indices.tif`, `real_mangalagiri_soilgrids.tif` |
| `datasets/meteorology/` | `clean_mangalagiri_daily_rainfall.csv`, `real_mangalagiri_era5_climate.csv` |

The original exports use a 740 × 714, approximately 30 m UTM 44N reference DEM and cover 1–29 June 2023. The radar, optical, and soil rasters provide VV/VH, NDVI/NDWI, and sand/clay respectively. The rainfall CSV needs `date` and `precip_mm_day`; the ERA5 CSV needs `date`, `et_mm_day`, and `temp_celsius`. The two series need the same dates in chronological order. `inputs.sha256` records the exact project exports used for this workflow.

## Run from the repository root

Use Python 3.11 and a platform with compatible PyTorch wheels. The full feature tensor occupies about 760 MiB before temporary arrays and graphs. The model uses CUDA when available and CPU otherwise.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256

python step1_ground_truth_wells.py
python step2_sparse_masking.py
python step3_assemble_expanded_features.py
python phase2_step1_sy_and_waterbalance.py
MPLBACKEND=Agg python train_and_benchmark_sota.py
```

The first two stages generate simulated daily well depths and raster-aligned supervision masks. The next two assemble the 13-channel feature tensor and calculate specific yield and runoff. The final script trains for 20 epochs when the checkpoint is absent and reuses `phys_stgat_sota.pt` if it already exists. It writes raw depth grids, station benchmark CSVs, and `mangalagiri_sota_recharge_calibrated.tif`. Fixed random seeds support repeatable setup. Training results may vary across hardware or library builds.

## Interpreting the experiment

Well-depth labels are a seeded rainfall-response simulation around fixed station metadata and anchor depths. The four spatial folds hold out wells from residual calibration only, and use one shared backbone trained with all wells. The basin-wide map calibrates with all available station residuals. Independent field validation would require observed well depths and fold-specific model training.
