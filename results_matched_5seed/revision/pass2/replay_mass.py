"""Replay the original training loop and count nonzero mass gradients at its outputs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from spatial_benchmark import run

OUT = Path(__file__).resolve().parent
original_objective = run.objective
counts = defaultdict(Counter)

def audited_objective(pred, edges, attr, fields, selected, y_train, mean, std, epoch, terms):
    with torch.no_grad():
        if terms[0] and epoch > 0 and std != 0:
            _, _, sy, phi = fields
            dh = (pred[:, 0] - pred[:, -1]) * std
            mismatch = sy * dh.relu() - phi
            active = (dh > 0) & (sy != 0) & (mismatch != 0)
            row = counts[epoch, "labelled" if len(selected) else "background"]
            row.update(cells=dh.numel(), positive_rise=int((dh > 0).sum()),
                       zero_mismatch=int(((dh > 0) & (mismatch == 0)).sum()),
                       active=int(active.sum()), patches=1)
    return original_objective(pred, edges, attr, fields, selected, y_train, mean, std, epoch, terms)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["core", "ablation_full"], required=True)
    parser.add_argument("--seed", type=int, choices=run.SEEDS)
    parser.add_argument("--fold", type=int, choices=range(4))
    args = parser.parse_args()
    replay_dir = OUT / args.variant
    replay_dir.mkdir(exist_ok=True)
    torch.set_num_threads(run.THREADS)
    torch.use_deterministic_algorithms(True)
    data = run.Dataset()
    run.objective = audited_objective
    variant = None if args.variant == "core" else args.variant
    for seed in run.SEEDS:
        if args.seed is not None and seed != args.seed:
            continue
        for fold, train, held in run.load_folds(data):
            if args.fold is not None and fold != args.fold:
                continue
            path = replay_dir / f"seed{seed}_fold{fold}.json"
            if path.exists():
                continue
            counts.clear()
            y = data.y[train]
            mean, sd = y.mean(), y.std()
            model, seconds = run.fit(data, train, y, mean, sd, seed, fold, variant)
            suffix, key, width = ("_core", "preds_raw", 50) if variant is None else ("", variant, 11)
            prediction, _ = run.predict(model, data, held, mean, sd, width)
            with np.load(run.OUT / "fold_runs" / f"seed{seed}_fold{fold}{suffix}.npz") as f:
                np.testing.assert_array_equal(f["train"], train)
                np.testing.assert_array_equal(f["held"], held)
                assert f["train_mean"] == mean and f["train_sd"] == sd
                error = float(np.max(np.abs(prediction - f[key])))
                np.testing.assert_allclose(prediction, f[key], rtol=0, atol=1e-6)
                if variant is None:
                    for name, value in model.state_dict().items():
                        np.testing.assert_array_equal(value.numpy(), f[f"model::{name}"])
            rows = [dict(epoch=e, patch_type=p, **c) for (e, p), c in sorted(counts.items())]
            expected = (20 * (2 * len(train) + 15) * 2500 if variant is None
                        else 10 * len(train) * 121)
            assert sum(r["cells"] for r in rows) == expected
            run.json_file(path, dict(seed=seed, fold=fold, variant=args.variant,
                          max_prediction_diff_m=error, training_sec=seconds, rows=rows))
            print(f"Verified {args.variant} {seed=} {fold=} {error=}", flush=True)

if __name__ == "__main__":
    main()
