"""Run the locked five-seed matched experiment from the repository root."""
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch import nn

from .diagnostics import basin, explain, mc_head
from .ml import fit_fold
from .model import Model, downhill, objective

OUT = Path("results_matched_5seed")
SEEDS = (42, 43, 44, 45, 46)
FEATURES = ["precipitation", "evapotranspiration", "air_temperature", "dem", "slope",
            "aspect", "curvature", "twi", "sar_vv", "sar_vh", "ndvi", "ndwi", "ks"]
ABLATIONS = {
    "ablation_full": (True, (True, True, True)),
    "ablation_no_physics": (True, (False, False, False)),
    "ablation_no_mass": (True, (False, True, True)),
    "ablation_no_head": (True, (True, False, True)),
    "ablation_no_smooth": (True, (True, True, False)),
    "ablation_isotropic": (False, (True, True, True)),
}
EPOCHS = 20
ABLATION_EPOCHS = 10
THREADS = 2
MACHINE_BASELINES = ("RandomForest", "VanillaRNN", "StandardLSTM", "IsotropicGCN_GRU", "ConvLSTM")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def json_file(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_fold(path, **data):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **data)
    temp.replace(path)


class Dataset:
    def __init__(self):
        root = Path("datasets")
        wells = root / "wells_and_targets"
        grids = root / "rasters"
        tensors = root / "tensors_and_params"
        self.stations = pd.read_csv(wells / "mapped_wells_metadata.csv")
        self.nodes = self.stations.node_id.to_numpy()
        self.coords = self.stations[["utm_x", "utm_y"]].to_numpy()
        with rasterio.open(grids / "real_mangalagiri_dem_30m.tif") as src:
            self.dem = src.read(1).astype(np.float32)
            self.pixel = abs(src.transform.a)
            self.pixel_area = abs(src.transform.a * src.transform.e)
            assert src.crs.to_epsg() == 32644
        with rasterio.open(grids / "real_mangalagiri_soilgrids.tif") as src:
            sand = src.read(1, out_shape=self.dem.shape)
            clay = src.read(2, out_shape=self.dem.shape)
        ks = 0.1 * np.exp(0.05 * sand / 100 - 0.03 * clay / 100)
        with np.load(tensors / "mangalagiri_climate_timeseries.npz", allow_pickle=True) as f:
            rain, et = f["precip"].sum()/1000, f["et"].sum()/1000
            self.dates = list(f["dates"].astype(str))
        with np.load(tensors / "mangalagiri_hydro_params.npz") as f:
            self.sy = f["sy"]
            phi = np.clip(rain - et - rain*f["c_runoff"], 0.005, 0.050)
        self.fields = (self.dem, ks, self.sy, phi)
        self.grid = np.arange(self.dem.size).reshape(self.dem.shape)
        self.x = torch.load(tensors / "expanded_features_X.pt", map_location="cpu", weights_only=True)
        with np.load(wells / "sparse_groundwater_target.npz") as f:
            self.y = f["Y"][self.nodes].astype(np.float64)
            assert np.all(f["M"][self.nodes] == 1)
        assert tuple(self.x.shape) == (528360, 29, 13)
        assert self.y.shape == (15, 29) and np.isfinite(self.y).all()
        assert np.array_equal(self.grid[self.stations.grid_row, self.stations.grid_col], self.nodes)
        self.zone = np.digitize(self.dem, [25, 45]) + 1

    def patch(self, top, bottom, left, right):
        region = np.s_[top:bottom, left:right]
        nodes = self.grid[region].ravel()
        edges, attrs = downhill(self.dem[region], self.pixel)
        fields = tuple(torch.tensor(array[region].ravel(), dtype=torch.float32) for array in self.fields)
        return self.x[nodes], edges, attrs, fields, nodes

    def station_patch(self, index, width):
        row, col = self.stations.loc[index, ["grid_row", "grid_col"]].astype(int)
        rows, cols = self.dem.shape
        top = np.clip(row-width//2, 0, rows-width)
        left = np.clip(col-width//2, 0, cols-width)
        return self.patch(top, top+width, left, left+width)

    def target_index(self, index, nodes):
        return np.flatnonzero(nodes == self.nodes[index]).item()


def load_folds(data):
    frozen = json.loads((OUT / "frozen_folds.json").read_text())
    ids = list(data.stations.well_id)
    assert frozen["station_order"] == ids
    assert [len(f["test"]) for f in frozen["folds"]] == [4, 4, 4, 3]
    assert sorted(w for f in frozen["folds"] for w in f["test"]) == sorted(ids)
    assert [f["fold"] for f in frozen["folds"]] == list(range(4))
    for fold in frozen["folds"]:
        train, held = (np.array([ids.index(w) for w in fold[key]]) for key in ("train", "test"))
        assert set(train).isdisjoint(held) and sorted([*train, *held]) == list(range(15))
        yield fold["fold"], train, held


def idw(origin, target, values):
    d2 = ((target[:, None] - origin[None])**2).sum(-1)
    assert (d2 > 0).all()
    w = 1/d2
    return w @ values / w.sum(axis=1)


def batches(data, train, y, mean, sd, width):
    labels = dict(zip(data.nodes[train], (y[:, -1]-mean)/sd))
    result = []
    for index in train:
        patch = data.station_patch(index, width)
        hits = [(j, labels[node]) for j, node in enumerate(patch[-1]) if node in labels]
        selected, values = zip(*hits)
        result.append((patch, list(selected), torch.tensor(values, dtype=torch.float32)))
    return result


def fit(data, train, y, mean, sd, seed, fold, variant=None):
    seed_all(seed)
    conditioned, terms = ABLATIONS.get(variant, (True, (True, True, True)))
    model = Model(conditioned)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    width = 50 if variant is None else 11
    epochs = EPOCHS if variant is None else ABLATION_EPOCHS
    labelled = batches(data, train, y, mean, sd, width)
    rng = np.random.default_rng(seed)
    row_count, col_count = data.dem.shape
    train_nodes = set(data.nodes[train])
    background = []
    if variant is None:
        for r in range(0, row_count-49, 50):
            for c in range(0, col_count-49, 50):
                if train_nodes.isdisjoint(data.grid[r:r+50,c:c+50].ravel()):
                    background.append((r,r+50,c,c+50))
    start = time.perf_counter()
    model.train()
    for epoch in range(1, epochs+1):
        if variant is None:
            jobs = labelled * 2 + [(background[j], [], None) for j in rng.choice(
                len(background), 15, replace=False)]
        else:
            jobs = labelled
        for i in rng.permutation(len(jobs)):
            patch, selected, values = jobs[i]
            if values is None:
                patch = data.patch(*patch)
            x, edges, attrs, fields, _ = patch
            optimizer.zero_grad()
            loss = objective(model(x, edges, attrs), edges, attrs, fields, selected,
                             values, mean, sd, epoch, terms)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{seed=} {fold=} {epoch=} {variant=}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        if variant is None:
            print(f"{seed=} {fold=} epoch {epoch}/{epochs} {time.perf_counter()-start:.1f}s", flush=True)
    return model.eval(), time.perf_counter()-start


def predict(model, data, locations, mean, sd, width, dropout=False):
    series, samples = [], []
    with torch.inference_mode():
        for i in locations:
            x, edges, attrs, _, nodes = data.station_patch(i, width)
            center = data.target_index(i, nodes)
            latent = model.latent(x, edges, attrs)[center]
            series.append(model.head(latent)[:, 0].numpy()*sd+mean)
            if dropout:
                samples.append(mc_head(model, latent[-1:].contiguous()).numpy().ravel()*sd+mean)
    return np.stack(series), np.asarray(samples)


def run_fold(data, fold, train, held, seed):
    y = data.y[train]
    mean, sd = y.mean(), y.std()
    if sd <= 0:
        raise ValueError("Training target scaler requires nonconstant depths")
    print(f"{seed=} {fold=} train_count={len(train)} test_count={len(held)} {mean=} {sd=}", flush=True)
    file = OUT / "fold_runs" / f"seed{seed}_fold{fold}.npz"
    intermediate = file.with_name(file.stem+"_core.npz")
    if not intermediate.exists():
        model, training_sec = fit(data, train, y, mean, sd, seed, fold)
        raw, draws = predict(model, data, held, mean, sd, 50, dropout=True)
        ref, _ = predict(model, data, train, mean, sd, 50)
        residuals = y[:, -1] - ref[:, -1]
        corrections = idw(data.coords[train], data.coords[held], residuals)
        started = time.perf_counter()
        endpoints, basin_std = basin(model, data, mean, sd)
        basin_sec = time.perf_counter()-started
        print(f"{seed=} {fold=} {training_sec=:.2f} {basin_sec=:.2f}", flush=True)
        # Persist this run's own fold-only weights in the numerical artifact for diagnostic retries.
        state = {f"model::{key}": v.detach().numpy() for key, v in model.state_dict().items()}
        save_fold(intermediate, held=held, train=train, preds_raw=raw,
                  preds_idw=raw+corrections[:, None], mc_draws=draws, basin_depth=endpoints,
                  basin_epistemic_std=basin_std, residual_sd=residuals.std(ddof=1),
                  train_mean=mean, train_sd=sd, training_sec=training_sec, basin_sec=basin_sec,
                  **state)
    with np.load(intermediate) as cached:
        assert np.array_equal(cached["train"], train) and np.array_equal(cached["held"], held)
        assert cached["train_mean"] == mean and cached["train_sd"] == sd
        results = {key: cached[key] for key in cached.files if not key.startswith("model::")}
        model = Model()
        model.load_state_dict({key.split("::")[1]: torch.from_numpy(cached[key])
                               for key in cached.files if key.startswith("model::")})
        model.eval()
    seed_all(seed)
    results["shap"] = explain(model, data, train, held, sd, seed)
    results.update(fit_fold(data.x, data.stations, train, held, y, seed, fold, mean, sd, data.dem.shape))
    for variant in ABLATIONS:
        model, seconds = fit(data, train, y, mean, sd, seed, fold, variant)
        results[variant], _ = predict(model, data, held, mean, sd, 11)
        print(f"{seed=} {fold=} {variant} {seconds:.2f}s", flush=True)
    save_fold(file, **results)


def main():
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    OUT.joinpath("fold_runs").mkdir(exist_ok=True)
    data = Dataset()
    folds = list(load_folds(data))
    n_edges = downhill(data.dem, data.pixel)[0].shape[1]
    assert n_edges == 1365149
    params = sum(p.numel() for p in Model().parameters() if p.requires_grad)
    config = dict(
        seeds=SEEDS, warm_start=False, deterministic_algorithms=True, torch_threads=THREADS,
        device="CPU", platform=platform.platform(), torch_version=torch.__version__,
        numpy_version=np.__version__, model="GRU(1 layer,64) + corrected GAT(8 heads) + residual LayerNorm + MLP",
        parameters=params, feature_order=FEATURES, x_shape=list(data.x.shape), dates=data.dates,
        strict_downhill_edges=n_edges, self_loops=data.dem.size, edges_with_self_loops=n_edges+data.dem.size,
        attention="destination-wise softmax; zero attributes for self-loops",
        epochs=EPOCHS, ablation_epochs=ABLATION_EPOCHS, selection="Fixed budgets; no validation-based selection",
        optimizer=dict(name="Adam", lr=0.001, weight_decay=0.00001, grad_norm=1.0),
        training_patch_size=50, ablation_patch_size=11, inference_stride=25, gaussian_sigma_cells=12.5,
        loss="150 final-day masked MSE + min(epoch/15,1)*(3 mass L1 + 1.5 head gradient) + first-difference MSE",
        scaler="Population mean/std across 29 days of training wells only",
        idw="p=2 Euclidean UTM; final-day train residual interpolated as constant depth offset over all days",
        bias_convention="predicted minus target", mc_passes=50, dropout=0.10,
        residual_sd="Sample SD of final-day raw fit residuals at training wells",
        basin_mc="Independent tile draws blended by squared normalized Gaussian weights",
        shap="Exact target incoming graph, reference features from training wells, 64 gradient samples",
        storage="Signed final depth difference times specific yield times pixel area",
        pixel_area_m2=data.pixel_area, labels="simulated",
        baselines=dict(RandomForest="100 trees, depth 8", VanillaRNN=60, StandardLSTM=60,
                       IsotropicGCN_GRU=30, ConvLSTM=25))
    config_path = OUT / "experiment_config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == json.loads(json.dumps(config)), "Run protocol changed"
    json_file(config_path, config)
    print(f"{params} trainable parameters, {n_edges} downhill edges, {data.dem.size} self-loops", flush=True)
    np.save(OUT / "targets.npy", data.y)
    for name in ("fold_mean", "nearest_well", "direct_idw"):
        result = np.empty(15)
        for _, train, held in folds:
            y = data.y[train]
            if name == "fold_mean":
                result[held] = y.mean()
            elif name == "nearest_well":
                dist = ((data.coords[held, None]-data.coords[train])**2).sum(-1)
                result[held] = y[dist.argmin(-1), -1]
            else:
                result[held] = idw(data.coords[train], data.coords[held], y[:, -1])
        np.save(OUT / f"{name}.npy", result)
    for seed in SEEDS:
        seed_all(seed)
        for fold, train, held in folds:
            if not (OUT / "fold_runs" / f"seed{seed}_fold{fold}.npz").exists():
                run_fold(data, fold, train, held, seed)


if __name__ == "__main__":
    main()
