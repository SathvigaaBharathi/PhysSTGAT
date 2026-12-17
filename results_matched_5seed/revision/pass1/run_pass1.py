"""Reproduce the referee's Pass 1 comparisons from the frozen benchmark."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

OUT = Path(__file__).resolve().parent
REVISION = OUT.parent
RUN = REVISION.parent
ROOT = RUN.parent
sys.path.insert(0, str(RUN))
from compute_all_metrics import SEEDS, compare, metrics, summarize

frozen = json.loads((RUN / "frozen_folds.json").read_text())
ids = frozen["station_order"]
truth = np.load(RUN / "targets.npy").astype(float)
raw = np.load(RUN / "preds_raw.npy").astype(float)
adjusted = np.load(RUN / "preds_idw.npy").astype(float)
final = truth[:, -1]
assert truth.shape == (15, 29) and raw.shape == adjusted.shape == (5, 15, 29)
folds = [
    (f["fold"], np.array([ids.index(w) for w in f["train"]]),
     np.array([ids.index(w) for w in f["test"]])) for f in frozen["folds"]
]
np.testing.assert_array_equal(sorted(np.concatenate([test for _, _, test in folds])), range(15))
assert [len(test) for _, _, test in folds] == [4, 4, 4, 3]

with (ROOT / "datasets/wells_and_targets/mapped_wells_metadata.csv").open() as file:
    metadata = {r["well_id"]: r for r in csv.DictReader(file)}
ij = tuple(np.array([int(metadata[w][key]) for w in ids]) for key in ("grid_row", "grid_col"))
xy = np.array([[float(metadata[w][key]) for key in ("utm_x", "utm_y")] for w in ids])
distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)

# Match the archived feature assembly, including the DEM dtype after each filter pass.
dem_path = ROOT / "datasets/rasters/real_mangalagiri_dem_30m.tif"
with rasterio.open(dem_path) as source:
    dem = source.read(1)
np.testing.assert_array_equal(dem[ij], [float(metadata[w]["elevation_dem_m"]) for w in ids])
dem = np.where(dem < -999, dem[dem > -999].min(), dem)

def filt(data, weights, axis):
    radius = len(weights) // 2
    widths = [(0, 0), (0, 0)]
    widths[axis] = (radius, radius)
    padded = np.pad(data, widths, mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(weights), axis=axis)
    return np.tensordot(windows, weights, axes=1)

g = np.exp(-np.arange(-4, 5)**2 / 2)
g /= g.sum()
smooth = filt(filt(dem, g, 0).astype(dem.dtype), g, 1).astype(dem.dtype).astype(float)
dx = filt(filt(smooth, [-1, 0, 1], 1), [1, 2, 1], 0) / 240
dy = filt(filt(smooth, [-1, 0, 1], 0), [1, 2, 1], 1) / 240
twi = np.clip(np.log(60 / np.maximum(.001, np.hypot(dx, dy))), 0, 20)
features = np.column_stack((dem[ij], twi[ij]))

def ridge(train, test, alpha):
    x = features[train]
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    a, b = (x - center) / scale, (features[test] - center) / scale
    mean = final[train].mean()
    weights = np.linalg.solve(a.T @ a / len(train) + alpha * np.eye(2),
                              a.T @ (final[train] - mean) / len(train))
    return mean + b @ weights

def repeated(x):
    return np.broadcast_to(x, (5, 15))

ranges = (2, 5, 10)
kriging_names = [f"{model}_{km}km" for km in ranges
                 for model in ("ordinary_kriging", "regression_kriging")]
pred = {name: np.full(15, np.nan) for name in
        ["final_day_fold_mean", "all_days_fold_mean", "ridge", "nearest_well", *kriging_names]}
mean_trajectory = np.full_like(truth, np.nan)
fold_stats, fit_stats = [], []
for fold, train, test in folds:
    np.testing.assert_array_equal(np.sort(train), np.setdiff1d(np.arange(15), test))
    for j, seed in enumerate(SEEDS):
        with np.load(RUN / "fold_runs" / f"seed{seed}_fold{fold}.npz") as saved:
            for key, expected in (("train", train), ("held", test),
                                  ("preds_raw", raw[j, test]),
                                  ("preds_idw", adjusted[j, test])):
                np.testing.assert_array_equal(saved[key], expected)
    mean_trajectory[test] = truth[train].mean(axis=0)
    pred["final_day_fold_mean"][test] = final[train].mean()
    pred["all_days_fold_mean"][test] = truth[train].mean()
    pred["nearest_well"][test] = final[train[distance[np.ix_(train, test)].argmin(axis=0)]]
    grid = (.01, .1, 1., 10., 100.)
    cv = [np.mean([(ridge(train[train != i], [i], a)[0] - final[i])**2
                   for i in train]) for a in grid]
    alpha = min(zip(cv, grid), key=lambda x: (x[0], -x[1]))[1]
    trend = ridge(train, test, alpha)
    pred["ridge"][test] = trend
    residuals = final[train] - ridge(train, train, alpha)
    for km in ranges:
        K = .8 * np.exp(-distance[np.ix_(train, train)] / (1000 * km)) + .2 * np.eye(len(train))
        system = np.block([[K, np.ones((len(train), 1))],
                           [np.ones((1, len(train))), np.zeros((1, 1))]])
        cov = .8 * np.exp(-distance[np.ix_(train, test)] / (1000 * km))
        weights = np.linalg.solve(system, np.vstack((cov, np.ones(len(test)))))[:-1]
        np.testing.assert_allclose(weights.sum(axis=0), 1)
        pred[f"ordinary_kriging_{km}km"][test] = final[train] @ weights
        pred[f"regression_kriging_{km}km"][test] = trend + residuals @ weights
        fit_stats.append(dict(fold=fold, range_km=km, ridge_alpha=alpha,
                              condition_number=float(np.linalg.cond(system)),
                              max_abs_weight=float(np.abs(weights).max())))
    error = raw[:, test, -1] - final[test]
    fold_stats.append(dict(fold=fold, held_out=[ids[i] for i in test],
                           rmse=summarize(np.sqrt((error**2).mean(axis=1))),
                           seed_mean_prediction_sse_m2=float((error.mean(axis=0)**2).sum()),
                           mean_seed_sse_m2=float((error**2).sum(axis=1).mean())))
for key in ("seed_mean_prediction_sse_m2", "mean_seed_sse_m2"):
    total = sum(row[key] for row in fold_stats)
    for row in fold_stats:
        row[key.replace("_m2", "_share")] = row[key] / total

pred = {name: repeated(values) for name, values in pred.items()}
np.testing.assert_allclose(pred["nearest_well"][0], np.load(RUN / "nearest_well.npy"))
np.testing.assert_allclose(pred["all_days_fold_mean"][0], np.load(RUN / "fold_mean.npy"), atol=1e-6)
archive_rows = list(csv.DictReader((REVISION / "baseline_predictions.csv").open()))
for name, target_key in (("ridge", "ridge"), ("final_day_fold_mean", "final_day_fold_mean"),
                         ("regression_kriging", "regression_kriging_5km")):
    for row in archive_rows:
        if row["model"] == name:
            j, i = SEEDS.index(int(row["seed"])), ids.index(row["well"])
            np.testing.assert_allclose(pred[target_key][j, i], float(row["predicted_m"]),
                                       rtol=0, atol=1e-8)

pred.update(phys_stgat_raw=raw[..., -1], phys_stgat_idw=adjusted[..., -1])
spatial = {name: metrics(values, truth) for name, values in pred.items()}
contrasts = [("ridge", "final_day_fold_mean"), ("phys_stgat_raw", "final_day_fold_mean"),
             ("phys_stgat_raw", "nearest_well"), ("regression_kriging_5km", "ridge")]
for km in ranges:
    ok, rk = f"ordinary_kriging_{km}km", f"regression_kriging_{km}km"
    contrasts.extend([(rk, ok), (rk, "nearest_well"), (ok, "nearest_well")])
pairs = {(a, b): compare(final, pred[a], pred[b]) for a, b in contrasts}
full = np.load(RUN / "ablation_full.npy").astype(float)[..., -1]
ablation = {p.stem: compare(final, np.load(p).astype(float)[..., -1], full)
            for p in sorted(RUN.glob("ablation_*.npy")) if p.stem != "ablation_full"}

def rise(x):
    return x[..., 0] - x[..., -1]

def anomalies(x):
    return x - x.mean(axis=-1, keepdims=True)

flat = np.repeat(mean_trajectory[:, :1], truth.shape[-1], axis=1)
trajectories = {"phys_stgat_raw": raw, "phys_stgat_idw": adjusted,
                "zero_change_flat": np.broadcast_to(flat, raw.shape),
                "training_mean_trajectory": np.broadcast_to(mean_trajectory, raw.shape)}
temporal = {}
for name, x in trajectories.items():
    temporal[name] = dict(endpoint_change_rmse=summarize(np.sqrt(((rise(x)-rise(truth))**2).mean(1))),
                          anomaly_rmse=summarize(np.sqrt(((anomalies(x)-anomalies(truth))**2).mean((1, 2)))),
                          mean_rise=summarize(rise(x).mean(1)))
np.testing.assert_allclose(rise(raw), rise(adjusted), atol=4e-6)
kaza = ids.index("AP_GUN_KZA_07")
seed_mean_error = raw[..., -1].mean(0) - final
details = dict(observed_mean_rise_m=float(rise(truth).mean()),
               raw_decline_station_seed_count=int((rise(raw) < 0).sum()),
               raw_decline_seed_mean_station_count=int((rise(raw).mean(0) < 0).sum()),
               kaza_seed_mean_sse_share=float(seed_mean_error[kaza]**2 / (seed_mean_error**2).sum()))

with (OUT / "predictions.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["seed", "fold", "station", "target_day29_m", *pred])
    for fold, _, test in folds:
        for j, seed in enumerate(SEEDS):
            for i in test:
                writer.writerow([seed, fold, ids[i], final[i], *(v[j, i] for v in pred.values())])
(OUT / "results.json").write_text(json.dumps(dict(spatial=spatial,
    paired={f"{a} vs {b}": info for (a, b), info in pairs.items()},
    temporal=temporal, folds=fold_stats, kriging_fits=fit_stats,
    ablation_paired_vs_full=ablation, details=details), indent=2, allow_nan=False) + "\n")

def label(name):
    return {
        "phys_stgat_raw": "Phys-STGAT raw",
        "phys_stgat_idw": "Phys-STGAT + IDW",
        "ridge": "Ridge",
        "final_day_fold_mean": "Final-day training mean",
        "all_days_fold_mean": "All-days training mean",
        "nearest_well": "Nearest training well",
        "zero_change_flat": "Zero change / flat trajectory",
        "training_mean_trajectory": "Training-fold mean trajectory",
    }.get(name, name.replace("_", " ").replace("km", " km").capitalize())

def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)

def interval(result):
    lo, hi = result["paired_station_bootstrap_95_ci_m"]
    return (f'{result["mean_seed_RMSE_difference_m"]:+.3f}', f'[{lo:+.3f}, {hi:+.3f}]',
            f'{result["exact_station_sign_permutation_p_two_sided"]:.5f}')

def mean_sd(result):
    return f'{result["mean"]:.3f} ± {result["std"]:.3f}'

report = [
    "# Pass 1 verified results",
    "Phys-STGAT manuscript review · 15 simulated wells · four frozen spatial folds · seeds 42–46",
    "## 1. Final-day depth and kriging sensitivity",
    table(["Comparator", "RMSE (m)", "MAE (m)", "R²", "Bias (m)"], [
        (label(name), mean_sd(score["RMSE_m"]), f'{score["MAE_m"]["mean"]:.3f}',
         f'{score["R2"]["mean"]:.3f}', f'{score["Bias_m"]["mean"]:+.3f}')
        for name, score in spatial.items()
    ]),
    "Errors are pooled across the 15 held-out stations within each seed. RMSE shows mean ± sample SD across seeds. Deterministic methods have the same predictions for every seed.",
    f'The coincident 2.834 m entries are distinct computations. Ridge gives {spatial["ridge"]["RMSE_m"]["mean"]:.6f} m and the all-days mean gives {spatial["all_days_fold_mean"]["RMSE_m"]["mean"]:.6f} m. The primary comparator is the final-day training mean.',
    "Kriging uses a fixed exponential correlation and nugget fraction 0.2. The 5 km e-folding distance carries over the locked v3 specification. The earlier protocol gives no independent physical justification for that scale. The 2 and 10 km settings test sensitivity, and the smallest observed RMSE does not determine the primary setting.",
    "## 2. Paired final-day RMSE comparisons",
    table(["Method A", "Reference B", "A − B (m)", "95% CI (m)", "Exact p"], [
        (label(a), label(b), *interval(values)) for (a, b), values in pairs.items()
    ]),
    "Negative differences favor A. Percentile intervals use 50,000 paired station draws and two-sided p-values use all 32,768 station-wise swaps. Each station's five seeds stay together. Comparisons are exploratory, unadjusted for multiplicity and conditional on these folds. Stations can be spatially dependent.",
    "Ridge and the final-day mean have similar errors. Raw Phys-STGAT has higher observed RMSE than the final-day mean, with a paired interval spanning zero. At 5 km, adding the ridge trend changes ordinary kriging RMSE by only 0.003 m. At 10 km, both kriging point estimates are lower than nearest well, with intervals spanning zero. Prediction error is sensitive to the kriging distance.",
    "## 3. Temporal reference predictions",
    table(["Method", "Endpoint-change RMSE (m)", "Demeaned anomaly RMSE (m)", "Mean rise (m)"], [
        (label(name), *(mean_sd(values[key]) for key in
          ["endpoint_change_rmse", "anomaly_rmse", "mean_rise"]))
        for name, values in temporal.items()
    ]),
    f'Simulated mean rise was {details["observed_mean_rise_m"]:.3f} m. Raw Phys-STGAT predicted decline in all {details["raw_decline_station_seed_count"]} station–seed cases. Endpoint rise is first-day depth minus last-day depth. A flat trajectory has zero demeaned anomaly. The training-fold mean trajectory averages the training wells at each day and implies a constant endpoint change within each fold. This gives a valid held-out comparison for the referee’s suggested mean-change reference.',
    "IDW adds a constant depth offset at each station, so the offset cancels in both metrics. For the early-change diagnostic, day 1 to day 5 covers four of 28 transitions. Uniform movement would put 14.3% of the change in that window. The archived diagnostic uses a median and excludes absolute endpoint changes below 0.01 m to limit the influence of near-zero denominators.",
    "## 4. Raw Phys-STGAT errors by frozen fold",
    table(["Frozen fold", "Held-out station IDs", "RMSE (m)", "Seed-mean prediction SSE (m²)",
           "Share", "Mean seed SSE share"], [
        (f["fold"], ", ".join(w.removeprefix("AP_GUN_") for w in f["held_out"]),
         mean_sd(f["rmse"]), f'{f["seed_mean_prediction_sse_m2"]:.2f}',
         f'{f["seed_mean_prediction_sse_share"]:.1%}', f'{f["mean_seed_sse_share"]:.1%}')
        for f in fold_stats
    ]),
    f'The fold IDs are zero-based, as in the frozen split. The SSE column first averages the predictions across seeds, matching the referee’s Table 7 check. The last column averages squared errors across seeds before calculating each fold’s share. Fold 1 contributes about 42% under either method. Kaza Tollgate accounts for {details["kaza_seed_mean_sse_share"]:.1%} of the seed-mean prediction SSE.',
    "## 5. Ablation contrasts against the matched full control",
    table(["Variant", "RMSE difference (m)", "95% CI (m)", "Exact p"], [
        (name.removeprefix("ablation_").replace("_", " ").capitalize(), *interval(values))
        for name, values in ablation.items()
    ]),
    "## Verification",
    "Every saved raw and IDW trajectory and the train/test station indices were checked against the 20 original fold files. The ridge, final-day mean and 5 km regression-kriging vectors matched the archived follow-up predictions to within 0.00000001 m. Nearest well and the all-days mean matched the saved benchmark vectors. The kriging weights sum to one in every fit. The JSON records the condition numbers, maximum absolute weights, and per-seed statistics. No Phys-STGAT model retraining was needed.",
    "Run `python results_matched_5seed/revision/pass1/run_pass1.py` from the repository root with NumPy and Rasterio. See `PROTOCOL.md` for the fixed comparison settings.",
]
(OUT / "VERIFIED_RESULTS.md").write_text("\n\n".join(report) + "\n")
