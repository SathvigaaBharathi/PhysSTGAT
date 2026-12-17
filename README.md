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

## Reproduce the baseline, ablation, and diagnostic analyses

After the core pipeline, run the following from the same checkout.

```sh
export MPLBACKEND=Agg
python run_baselines.py
python benchmark_summary.py
python run_ablations.py
python explainability_shap.py
python mc_dropout_uncertainty.py
```

| Command | Outputs and evaluation protocol |
| --- | --- |
| `run_baselines.py` | Random Forest, RNN, LSTM, isotropic GCN–GRU, and ConvLSTM fitted separately in four spatial folds. Writes `baseline_evaluation_results.csv`, station metrics, and prediction arrays. |
| `benchmark_summary.py` | Combines actual baseline results and the two SOTA station CSVs into `comprehensive_model_benchmark_comparison.csv`. The evaluation column records the different holdout protocols. SOTA final-day statistics use depths rounded in the source CSVs. |
| `run_ablations.py` | Five variants and a full control trained with the same local-window fold protocol. Writes `ablation_evaluation_results.csv`, station metrics, and prediction arrays. The full control is computed during the run. The default initializes each fold independently. For the historical shared initialization, pass `--warm-start phys_stgat_sota.pt`. That checkpoint is trained using all wells and can carry held-out information into a fold. |
| `explainability_shap.py` | Uses the SOTA checkpoint for feature, temporal, spatial, and station attributions. The GRU and depth head form the explanation model, with graph attention bypassed. Writes figures and tables under `outputs/figures/phase4/` and `outputs/tables/phase4/`. |
| `mc_dropout_uncertainty.py` | Uses the SOTA checkpoint and 50 stochastic depth-head passes to produce final-day uncertainty GeoTIFFs, maps, and station/zonal tables in the same output directories. Intervals describe model variation on simulated targets. Station total intervals use a fixed historical residual scale. |

The ablation control uses the ablation loss definitions and local windows, so its scores describe a separate evaluation from the basin-wide SOTA training and IDW calibration. All four workflows use the same simulated well-depth target series.

## Five-seed spatial benchmark

The spatial benchmark uses four frozen station folds and seeds 42–46.
Run the following commands from the repository root after placing the required
inputs at the paths listed in `results_matched_5seed/inputs_and_code.sha256`.
The archived benchmark environment used Python 3.9, PyTorch Geometric 2.6.1,
and scikit-learn 1.6.1. Use those versions for the commands below.

```sh
python -u -m spatial_benchmark.run
python results_matched_5seed/compute_all_metrics.py
python results_matched_5seed/revision/run_followup.py
python results_matched_5seed/revision/pass1/run_pass1.py
python results_matched_5seed/revision/pass2/audit_grids.py
python results_matched_5seed/revision/pass2/replay_mass.py --variant ablation_full
python results_matched_5seed/revision/pass2/summarize_pass2.py
python results_matched_5seed/revision/pass2/audit_submission_diagnostics.py
```

See `results_matched_5seed/RUN_PROTOCOL.md` and
`results_matched_5seed/revision/pass1/PROTOCOL.md` for the evaluation settings.
The scripts generate the numerical outputs locally.
