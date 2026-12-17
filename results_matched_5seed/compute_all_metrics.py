"""Assemble complete raw fold artifacts and calculate standardized numerical outputs."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
SEEDS = [42, 43, 44, 45, 46]
MODELS = (
    "preds_raw", "preds_idw", "RandomForest", "VanillaRNN", "StandardLSTM",
    "IsotropicGCN_GRU", "ConvLSTM", "ablation_full", "ablation_no_physics",
    "ablation_no_mass", "ablation_no_head", "ablation_no_smooth", "ablation_isotropic",
)
SPATIAL = ("fold_mean", "nearest_well", "direct_idw")


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "per_seed": values.tolist()}


def metrics(pred, true):
    assert pred.shape in ((5, 15), (5, 15, 29))
    final = pred[..., -1] if pred.ndim == 3 else pred
    observed = true[:, -1]
    error = final - observed
    mse = np.mean(error**2, axis=1)
    scores = {"RMSE_m": np.sqrt(mse), "MAE_m": np.abs(error).mean(axis=1),
              "R2": 1-mse/observed.var(), "Bias_m": error.mean(axis=1)}
    if pred.ndim == 3:
        y_center = true - true.mean(axis=-1, keepdims=True)
        p_center = pred - pred.mean(axis=-1, keepdims=True)
        variance = np.mean(y_center**2, axis=-1)
        nse = 1 - ((pred - true)**2).mean(axis=-1) / variance
        std_y = np.sqrt(variance)
        std_p = pred.std(axis=-1)
        denom = std_y * std_p
        correlation = np.divide(np.mean(p_center*y_center, axis=-1), denom,
                                out=np.zeros_like(std_p), where=denom > 1e-12)
        kge = 1 - np.sqrt((correlation-1)**2 + (std_p/std_y-1)**2
                          + (pred.mean(axis=-1)/true.mean(axis=-1)-1)**2)
        scores.update(NSE=nse.mean(axis=1), KGE=kge.mean(axis=1))
    return {name: summarize(values) for name, values in scores.items()}


def compare(y, raw, comparator):
    # Pair by station, preserving each station's vector of five repeated seed results.
    a = (raw-y)**2
    b = (comparator-y)**2
    statistic = lambda x, z: (np.sqrt(x.mean(axis=-1)) - np.sqrt(z.mean(axis=-1))).mean(axis=-1)
    point = statistic(a, b)
    indices = np.random.default_rng(42).integers(0, len(y), size=(50000, len(y)))
    bootstrap = statistic(a[:, indices].transpose(1, 0, 2), b[:, indices].transpose(1, 0, 2))
    swap = np.array(list(product([False, True], repeat=len(y))))[:, None, :]
    null = statistic(np.where(swap, b, a), np.where(swap, a, b))
    return {
        "mean_seed_RMSE_difference_m": float(point),
        "paired_station_bootstrap_95_ci_m": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "bootstrap_replicates": len(indices),
        "exact_station_sign_permutation_p_two_sided": float((np.abs(null) >= abs(point)-1e-12).mean()),
        "permutations": len(null),
    }


def main():
    frozen = json.loads((OUT / "frozen_folds.json").read_text())
    config = json.loads((OUT / "experiment_config.json").read_text())
    expected = {(s, f) for s in SEEDS for f in range(4)}
    missing = [(s, f) for s, f in sorted(expected)
               if not (OUT / "fold_runs" / f"seed{s}_fold{f}.npz").exists()]
    if missing:
        raise SystemExit(f"Complete fold results required before aggregation. Missing {missing}")
    truth = np.load(OUT / "targets.npy")
    predictions = {key: np.full((5, 15, 29), np.nan) for key in MODELS}
    station_mc = np.full((5, 15, 50), np.nan)
    station_resid = np.full((5, 15), np.nan)
    shap = np.full((5, 15, 29, 13), np.nan)
    timing, storage, uncertainty = [], [], []
    with np.load(OUT.parent / "datasets/tensors_and_params/mangalagiri_hydro_params.npz") as f:
        sy = f["sy"]
    # Recover the elevation-only zone codes using the exact preprocessing grid.
    import rasterio
    with rasterio.open(OUT.parent / "datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
        zone = np.digitize(src.read(1), [25, 45])+1
    for j, seed in enumerate(SEEDS):
        maps = []
        sigma_maps = []
        for split in frozen["folds"]:
            fold = split["fold"]
            order = frozen["station_order"]
            held = [order.index(well) for well in split["test"]]
            training = [order.index(well) for well in split["train"]]
            with np.load(OUT / "fold_runs" / f"seed{seed}_fold{fold}.npz") as run:
                np.testing.assert_array_equal(run["held"], held)
                np.testing.assert_array_equal(run["train"], training)
                for name in MODELS:
                    predictions[name][j, held] = run[name]
                station_mc[j, held] = run["mc_draws"]
                station_resid[j, held] = run["residual_sd"]
                shap[j, held] = run["shap"]
                maps.append(run["basin_depth"])
                sigma_maps.append(run["basin_epistemic_std"])
                timing.append(dict(seed=seed, fold=fold, training_sec=float(run["training_sec"]),
                                   basin_inference_sec=float(run["basin_sec"]),
                                   train_mean_m=float(run["train_mean"]), train_sd_m=float(run["train_sd"])))
        maps = np.mean(maps, axis=0)
        np.save(OUT / f"basin_day0_seed{seed}.npy", maps[0])
        np.save(OUT / f"basin_day29_seed{seed}.npy", maps[1])
        # Average fold epistemic SDs, keeping fold model disagreement out of the within-model quantity.
        sigma_map = np.mean(sigma_maps, axis=0)
        np.save(OUT / f"basin_epistemic_sd_seed{seed}.npy", sigma_map)
        dh = maps[0]-maps[1]
        storage.append(dict(seed=seed, basin_mean_rise_m=float(dh.mean()),
                            storage_rise_mcm=float(np.sum(dh*sy, dtype=np.float64)*config["pixel_area_m2"]/1e6)))
        epi = station_mc[j].std(axis=-1)
        total = np.hypot(epi, station_resid[j])
        errors = abs(truth[:, -1]-station_mc[j].mean(axis=-1))
        uncertainty.append(dict(
            seed=seed, basin_mean_epistemic_sd_m=float(sigma_map.mean()),
            station_mean_epistemic_sd_m=float(epi.mean()), station_mean_total_sd_m=float(total.mean()),
            station_mean_epistemic_width95_m=float((3.92*epi).mean()),
            station_mean_total_width95_m=float((3.92*total).mean()),
            epistemic_coverage=float((errors <= 1.96*epi).mean()),
            total_coverage=float((errors <= 1.96*total).mean()),
            **{f"zone_{z}_mean_epistemic_sd_m": float(sigma_map[zone == z].mean()) for z in (1, 2, 3)}))

    for name, arr in {**predictions, "mc_station_draws": station_mc,
                      "mc_residual_sd": station_resid, "shap_attributions_m": shap}.items():
        assert np.isfinite(arr).all(), name
        np.save(OUT / f"{name}.npy", arr)
    spatial = {name: np.broadcast_to(np.load(OUT / f"{name}.npy"), (5, 15)) for name in SPATIAL}
    scores = {name: metrics(arr, truth) for name, arr in {**predictions, **spatial}.items()}
    tests = {name: compare(truth[:, -1], predictions["preds_raw"][:, :, -1], arr)
             for name, arr in {"nearest_well": spatial["nearest_well"],
                               "ConvLSTM": predictions["ConvLSTM"][:, :, -1]}.items()}
    units = list(config["feature_order"])
    # Sum per-day signed SHAP values within a feature, then average magnitudes across OOF wells and seeds.
    importance = abs(shap.sum(axis=2)).mean(axis=(0, 1))
    shap_features = [dict(feature=name, mean_abs_shap_m=float(v),
                          relative_importance_pct=float(100*v/importance.sum()))
                     for name, v in zip(units, importance)]
    daily_precip = [{"date": date, "mean_signed_shap_m": float(a), "mean_abs_shap_m": float(b)}
                    for date, a, b in zip(config["dates"], shap[..., 0].mean(axis=(0, 1)),
                                          abs(shap[..., 0]).mean(axis=(0, 1)))]
    stations = []
    for i, well in enumerate(frozen["station_order"]):
        stations.append({
            "well_id": well, "observed_m": float(truth[i, -1]),
            **{f"{name}_{stat}_m": summarize(predictions[name][:, i, -1])[stat]
               for name in ("preds_raw", "preds_idw") for stat in ("mean", "std")}})
    result = dict(
        metrics=scores, paired_comparisons=tests, station_final_day=stations,
        basin_storage=storage, basin_storage_summary={
            key: summarize([row[key] for row in storage]) for key in storage[0] if key != "seed"},
        mc_dropout=uncertainty, mc_dropout_summary={
            key: summarize([row[key] for row in uncertainty]) for key in uncertainty[0] if key != "seed"},
        shap_features=shap_features, daily_precipitation_shap=daily_precip, runtimes=timing)
    (OUT / "all_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    per_seed = [{"model": name, "metric": metric, "seed": seed, "value": value}
                for name, details in scores.items() for metric, stats in details.items()
                for seed, value in zip(SEEDS, stats["per_seed"])]
    for name, rows in (("metrics_per_seed", per_seed), ("station_final_day", stations),
                       ("fold_runtimes", timing), ("basin_storage", storage), ("mc_dropout", uncertainty),
                       ("shap_features", shap_features), ("shap_daily_precipitation", daily_precip)):
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    text = ["# Matched five-seed spatial benchmark", "",
            "The 15 held-out station predictions are pooled within each seed. Values show seed mean ± sample SD.",
            "Well depths are simulated. Bias is prediction minus target.", "",
            "## Final-day spatial and 29-day temporal metrics", ""]
    keys = ("RMSE_m", "MAE_m", "R2", "Bias_m", "NSE", "KGE")
    table(text, ["Model", *keys],
          [[name, *[format_stats(details[k]) if k in details else "—" for k in keys]]
           for name, details in scores.items()])
    text += ["", "## Paired final-day comparisons", "",
             "Station-level pairing preserves all five seeds per station. Differences are raw model minus comparator.",
             "These are conditional on the frozen folds and simulated experiment.", ""]
    table(text, ["Comparator", "RMSE difference (m)", "95% bootstrap CI (m)", "Exact two-sided p"],
          [[name, f"{stats['mean_seed_RMSE_difference_m']:.4f}",
            ", ".join(f"{x:.4f}" for x in stats["paired_station_bootstrap_95_ci_m"]),
            f"{stats['exact_station_sign_permutation_p_two_sided']:.6f}"] for name, stats in tests.items()])
    for title, rows in (("Station-by-station final-day depths", stations),
                        ("Basin storage proxy", storage), ("MC dropout", uncertainty),
                        ("Full-model SHAP by feature", shap_features),
                        ("Daily precipitation attribution", daily_precip)):
        text += ["", "## " + title, ""]
        table(text, list(rows[0]), [list(row.values()) for row in rows])
    (OUT / "SUMMARY_REPORT.md").write_text("\n".join(text)+"\n")


def format_stats(stats):
    return f"{stats['mean']:.4f} ± {stats['std']:.4f}"


def table(text, columns, rows):
    text.append("| " + " | ".join(columns) + " |")
    text.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        text.append("| " + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) + " |")


if __name__ == "__main__":
    main()
