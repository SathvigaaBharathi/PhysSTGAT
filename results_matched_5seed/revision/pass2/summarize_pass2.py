"""Summarize verified Pass 2 diagnostics without changing any benchmark files."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
RUN = OUT.parents[1]
grid = json.loads((OUT / "grid_audit.json").read_text())
seeds = range(42, 47)
folds = range(4)
files = [OUT / "ablation_full" / f"seed{s}_fold{f}.json" for s in seeds for f in folds]
runs = [json.loads(path.read_text()) for path in files]
assert [(r["seed"], r["fold"]) for r in runs] == [(s, f) for s in seeds for f in folds]
assert all(r["variant"] == "ablation_full" for r in runs)

def aggregate(rows):
    cells = sum(row["cells"] for row in rows)
    active = sum(row["active"] for row in rows)
    return dict(cells=cells, active=active, fraction=active / cells,
                positive=sum(row["positive_rise"] for row in rows),
                zero_mismatch=sum(row["zero_mismatch"] for row in rows))

all_rows = [row for r in runs for row in r["rows"]]
mass = dict(overall=aggregate(all_rows),
            by_epoch={e: aggregate([row for row in all_rows if row["epoch"] == e])
                      for e in range(1, 11)},
            by_fold={f: aggregate([row for r in runs if r["fold"] == f for row in r["rows"]])
                     for f in folds},
            by_seed={s: aggregate([row for r in runs if r["seed"] == s for row in r["rows"]])
                     for s in seeds},
            by_run=[dict(seed=r["seed"], fold=r["fold"], **aggregate(r["rows"])) for r in runs],
            max_archive_prediction_diff_m=max(r["max_prediction_diff_m"] for r in runs))
assert mass["overall"]["cells"] == 272250
assert mass["overall"]["active"] + mass["overall"]["zero_mismatch"] == mass["overall"]["positive"]

# For context only: sign of the final main-model basin predictions, with no training interpretation.
inference = []
for seed in seeds:
    for fold in folds:
        with np.load(RUN / "fold_runs" / f"seed{seed}_fold{fold}_core.npz") as f:
            maps = f["basin_depth"]
        assert maps.shape == (2, 740, 714) and np.isfinite(maps).all()
        inference.append(dict(seed=seed, fold=fold, cells=maps[0].size,
                              positive_rise=int((maps[0] > maps[1]).sum())))

(OUT / "results.json").write_text(json.dumps(dict(mass_matched_control=mass,
    main_model_basin_inference=inference, grids=grid), indent=2, allow_nan=False) + "\n")

def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])

def count_share(count, total):
    return f"{count:,} / {total:,} ({count / total:.2%})"

def key_rows(aggregates):
    return [(key, f'{x["active"]:,}', f'{x["cells"]:,}', f'{x["fraction"]:.2%}')
            for key, x in aggregates.items()]

n = grid["cells"]
phi = grid["phi_mm"]["percentiles"]
bounds = grid["phi_bounds"]
whole = mass["overall"]
sy = grid["sy_bounds"]
runoff = grid["runoff_bounds"]
positive_inference = sum(row["positive_rise"] for row in inference)
total_inference = sum(row["cells"] for row in inference)
report = [
    "# Pass 2 verified results",
    "Phys-STGAT manuscript review · Original inputs and frozen folds · Diagnostic replay only",
    "## 1. When the mass penalty supplied a gradient",
    f'The mass penalty supplied a nonzero gradient with respect to predicted endpoint rise in **{count_share(whole["active"], whole["cells"])}** training cell evaluations for the matched full ablation control. This covers all five seeds and four folds, 10 epochs per run, with the original 11 × 11 station-centred patches. Cells count once per patch visit, so repeated visits count separately.',
    "For a positive loss weight and positive specific yield, the gradient is nonzero when the predicted rise is positive and the storage mismatch is nonzero. PyTorch assigns a zero ReLU derivative at zero. A cell predicting zero rise or decline still contributes a penalty value but its mass-term gradient is zero. The fraction measures gradient activity at model outputs. Gradient magnitude and interaction with other loss terms are separate quantities.",
    table(["Epoch", "Active cells", "Cell evaluations", "Active share"], key_rows(mass["by_epoch"])),
    table(["Frozen fold", "Active cells", "Cell evaluations", "Active share"], key_rows(mass["by_fold"])),
    table(["Seed", "Active cells", "Cell evaluations", "Active share"], key_rows(mass["by_seed"])),
    f'Each replay starts from fresh seeded weights and uses only the fold’s training labels and scaler. The held-out predictions matched the archived ablation predictions to a maximum absolute difference of {mass["max_archive_prediction_diff_m"]:.9g} m. These counts directly address the Table 6 control. The main 50 × 50 model used a different budget and background patches. Its training-gradient share remains unmeasured. Its archived final basin maps showed positive rise in {count_share(positive_inference, total_inference)} cell predictions across 20 fold models. That is a final inference statistic.',
    "## 2. How often the water-balance target Φ hit the bounds",
    f'The 29-day climate tensor contains {grid["precipitation_mm"]:.3f} mm precipitation and {grid["et_mm"]:.3f} mm ET. Before clipping, net input ranged from {grid["net_mm"]["percentiles"]["min"]:.3f} to {grid["net_mm"]["percentiles"]["max"]:.3f} mm. The loss target is clipped to 5–50 mm on the 528,360-cell training grid.',
    table(["Target category", "Cells", "Share"], [
        (label, f"{bounds[key]:,}", f"{bounds[key]/n:.2%}") for label, key in
        [("5 mm floor", "lower"), ("Between 5 and 50 mm", "interior"), ("50 mm ceiling", "upper")]
    ]),
    f'Φ had a median of {phi["median"]:.3f} mm, an interquartile range of {phi["p25"]:.3f}–{phi["p75"]:.3f} mm, and a maximum of {phi["max"]:.3f} mm. The target is partially floor-clipped and retains spatial variation through the runoff grid.',
    "## 3. What the code did with high soil raster values",
    "The values above 100 are stored sand or clay values entering the formulas. The derived conductivity is in m/day. The uint8 GeoTIFF declares 0 as nodata. Its maximum of 255 occurs in both bands on the same native cells and is outside the intended percentage range. The export does not document what 255 represents.",
    table(["Grid and use", "Either band above 100", "Both bands equal 255",
           "Declared nodata in either band"], [
        (label, count_share(x["either_gt100"], x["cells"]),
         f'{x["both_255"]:,}', f'{x["either_declared_nodata"]:,}')
        for label, x in [(name, grid["soil"][key]) for (name, key) in [
            ("Native texture raster", "native"), ("Nearest-neighbour grid for loss Kₛ", "nearest"),
            ("Bilinear grid for Sᵧ, C and input feature Kₛ", "bilinear")]]
    ]),
    f'The head-gradient loss used the nearest-neighbour values directly, without masking 255 or capping soil values at 100. Its derived Kₛ ranged from {grid["soil"]["nearest"]["ks_m_day"]["percentiles"]["min"]:.6f} to {grid["soil"]["nearest"]["ks_m_day"]["percentiles"]["max"]:.6f} m/day, and no cell exceeded 100 m/day. The input feature takes the bilinear conductivity grid and standardises it. Its values match the archived model feature within {grid["ks_feature_max_standardized_absolute_difference"]:.2e} standardised units, with the same feature on every day.',
    f'The specific-yield and runoff preprocessing also used the bilinear texture values directly, then clipped the derived outputs. Sᵧ hit its 0.28 ceiling in {count_share(sy["upper"], n)} cells, all from the {grid["high_texture_cells"]:,} cells with texture above 100. No cells hit the Sᵧ floor. The runoff coefficient ranged from {grid["runoff"]["percentiles"]["min"]:.4f} to {grid["runoff"]["percentiles"]["max"]:.4f}. It reached neither its 0.05 floor ({runoff["lower"]} cells) nor its 0.65 ceiling ({runoff["upper"]} cells). Both reconstructed grids matched the archived arrays exactly.',
    "## Reproduction",
    "Use the benchmark Python environment. This replay used NumPy 1.26.4, PyTorch 2.2.2, and PyTorch Geometric 2.6.1. From the repository root, run the following commands. The replay saves one JSON per seed and fold. The raster audit verifies the input and code hashes against the original benchmark manifest.",
    "```sh\npython results_matched_5seed/revision/pass2/audit_grids.py\npython results_matched_5seed/revision/pass2/replay_mass.py --variant ablation_full\npython results_matched_5seed/revision/pass2/summarize_pass2.py\n```",
]
(OUT / "VERIFIED_RESULTS.md").write_text("\n\n".join(report) + "\n")
