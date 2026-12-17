# Matched Phys-STGAT run protocol

This run uses the 15 station identifiers and four fold assignments in `frozen_folds.json`, copied by station identity from the archived audit. The station IDs in the local data use the `AP_GUN_…` form. Labels are simulated. GIS inputs are shared across the grid, while each fit receives well-depth labels from its training fold only.

The published SOTA driver uses edge-wide softmax and has neither explicit self-loops nor the corrected residual connection. The corrected local audit implementation motivated the runner in `spatial_benchmark`. The runner uses one self-loop per cell and reports the downhill and self-loop edge counts separately. The isotropic ablation uses the same downhill graph and removes terrain attributes from the attention score.

Each core model is trained for a fixed 20 epochs. Ablations use a fixed 10 epochs on 11 × 11 local windows. All six ablation variants use the same supervised masks, loss definitions, optimizer settings, and per-seed initialization procedure. The no-physics variant disables all three regularizers. Target scaling uses all 29 days from training wells. No pretrained checkpoint is loaded. A completed core artifact may preserve its own freshly trained fold weights for post-training diagnostics or a diagnostic retry.

Final-day station residuals at training wells are interpolated with unsmoothed inverse squared UTM distance. The resulting correction is added as a constant offset to the 29-day prediction because the specified calibration uses final-day residuals only. The simple training-fold mean uses the same 29-day training mean as the fold scaler. The nearest and direct IDW baselines use the final-day training depths.

Basin endpoint maps average the four fold-model maps within each seed. Storage is the signed change from first to last predicted depth multiplied by specific yield and pixel area. Map uncertainty averages fold-wise epistemic standard deviations and excludes between-fold model disagreement. Gaussian blending propagates independent tile variances. Station intervals use 50 draws from each station's held-out model. The total interval adds the sample standard deviation of training-well final-day fit residuals in quadrature. Coverage describes this simulated sample.

SHAP changes input features with graph topology and attributes fixed. The full forward pass runs over the exact incoming receptive field of a target node, and the runner verifies its prediction against the complete local tile before attribution. Training-fold well features supply reference trajectories. The numerical outputs preserve per-day, per-channel SHAP values in metres.

Run from the repository root with Python, PyTorch, PyTorch Geometric, NumPy, pandas, Rasterio, scikit-learn, and SHAP installed. The project ran with Python 3.9, Torch 2.2.2, PyG 2.6.1, NumPy 1.26.4, scikit-learn 1.6.1, and SHAP 0.46.0.

```sh
set -o pipefail
python -u -m spatial_benchmark.run 2>&1 | tee -a results_matched_5seed/execution.log
python results_matched_5seed/compute_all_metrics.py
```

The final aggregation rejects incomplete runs. Complete fold outputs are saved independently before aggregation. No figures or LaTeX tables are produced.
