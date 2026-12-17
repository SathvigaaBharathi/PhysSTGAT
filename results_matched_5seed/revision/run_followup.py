"""Reproduce the frozen follow-up analyses using the archived folds."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
ROOT = RUN.parent
sys.path.insert(0, str(RUN))
from compute_all_metrics import compare, summarize

SPEC = "1ed373d01661b7b59aca5294709bc1bc6a6701ff87e6b2bfc2ab42871083b8aa"
assert hashlib.sha256((OUT / "BASELINE_PROTOCOL.md").read_bytes()).hexdigest() == SPEC
seeds = range(42, 47)
frozen = json.loads((RUN / "frozen_folds.json").read_text())
ids = frozen["station_order"]
truth = np.load(RUN / "targets.npy").astype(float)
raw = np.load(RUN / "preds_raw.npy").astype(float)
adjusted = np.load(RUN / "preds_idw.npy").astype(float)
rmse = lambda x, axis=None: np.sqrt(np.mean(x*x, axis=axis))

def save_csv(name, records):
    with (OUT / f"{name}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def rank(x):
    return np.array([(x < v).sum() + ((x == v).sum()+1)/2 for v in x])

def corr(x, y):
    x, y = x-x.mean(), y-y.mean()
    denom = np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/denom) if denom > 1e-12 else None

def change(x):
    return x[..., 0]-x[..., -1]

def demean(x):
    return x-x.mean(axis=-1, keepdims=True)

transient, station = [], []
for i, name in enumerate(ids):
    station.append(dict(well=name, target_final=truth[i,-1], truth_rise=change(truth[i]),
        raw_final=raw[:,i,-1].mean(), raw_final_sd=raw[:,i,-1].std(ddof=1),
        adjusted_final=adjusted[:,i,-1].mean(), adjusted_final_sd=adjusted[:,i,-1].std(ddof=1),
        raw_rise=change(raw[:,i]).mean(), adjusted_rise=change(adjusted[:,i]).mean(),
        raw_rise_error=(change(raw[:,i])-change(truth[i])).mean()))
for name, arr in (("raw",raw),("idw",adjusted),("target",np.broadcast_to(truth,raw.shape))):
    for j, seed in enumerate(seeds):
        for i, well in enumerate(ids):
            x=arr[j,i]
            early=x[0]-x[4]
            total=change(x)
            # Signed fraction can exceed 1 or be negative when subsequent changes reverse.
            transient.append(dict(model=name,seed=seed,well=well,early_rise_m=early,
                total_rise_m=total,signed_fraction=early/total if abs(total)>=.01 else "",
                absolute_path_share=np.abs(np.diff(x[:5])).sum()/max(1e-12,np.abs(np.diff(x)).sum())))
save_csv("transient_by_station_seed", transient)
save_csv("heldout_stations", station)
diagnostics = {}
for name in ("preds_raw","preds_idw","ConvLSTM","RandomForest","VanillaRNN",
             "StandardLSTM","IsotropicGCN_GRU"):
    y=np.load(RUN / f"{name}.npy").astype(float)
    diagnostics[name]=dict(
        anomaly_rmse=summarize(rmse(demean(y)-demean(truth), axis=(1,2))),
        rise_rmse=summarize(rmse(change(y)-change(truth), axis=1)),
        temporal_pearson_by_seed=[[corr(p,t) for p,t in zip(a,truth)] for a in y],
        endpoint_pearson=summarize([corr(a[:,-1],truth[:,-1]) for a in y]),
        endpoint_spearman=summarize([corr(rank(a[:,-1]),rank(truth[:,-1])) for a in y]),
        rise_days_20_26=summarize((y[:,:,19]-y[:,:,25]).mean(1)))
for name in ("raw","idw","target"):
    rows=[r for r in transient if r["model"]==name]
    diagnostics[f"{name}_early"]=dict(
        median_fraction=float(np.median([r["signed_fraction"] for r in rows if r["signed_fraction"]!=""])),
        excluded=int(sum(r["signed_fraction"]=="" for r in rows)),
        median_absolute_path_share=float(np.median([r["absolute_path_share"] for r in rows])),
        mean_early_rise=float(np.mean([r["early_rise_m"] for r in rows])),
        mean_total_rise=float(np.mean([r["total_rise_m"] for r in rows])))
shap=np.load(RUN/"shap_attributions_m.npy")
imp=np.abs(shap.sum(axis=2)).mean(axis=1)
features=json.loads((RUN/"experiment_config.json").read_text())["feature_order"]
save_csv("shap_seed_ranks",[dict(seed=seed,feature=f,rank=14-rank(a)[k],importance_m=a[k])
    for seed,a in zip(seeds,imp) for k,f in enumerate(features)])
diagnostics["shap_rank_spearman_pairs"]=[corr(rank(a),rank(b)) for a,b in itertools.combinations(imp,2)]
full=np.load(RUN/"ablation_full.npy")[:,:,-1]
ablations=sorted(p.stem for p in RUN.glob("ablation_*.npy") if p.stem!="ablation_full")
diagnostics["paired_ablations"]={name:dict(difference=summarize(rmse(
    np.load(RUN/f"{name}.npy")[:,:,-1]-truth[:,-1],axis=1)-rmse(full-truth[:,-1],axis=1)),
    paired=compare(truth[:,-1],np.load(RUN/f"{name}.npy")[:,:,-1],full)) for name in ablations}

# Equivalent separable filters to assembly's Gaussian (sigma 1, radius 4) and Sobel.
with rasterio.open(ROOT/"datasets/rasters/real_mangalagiri_dem_30m.tif") as src:
    dem=src.read(1)
dem=np.where(dem < -999, dem[dem > -999].min(), dem)
def filt(a,w,axis):
    radi=len(w)//2
    widths=[(0,0),(0,0)]
    widths[axis]=(radi,radi)
    padded=np.pad(a,widths,mode="symmetric")
    return np.tensordot(np.lib.stride_tricks.sliding_window_view(padded,len(w),axis=axis),w,axes=1)
g=np.exp(-np.arange(-4,5)**2/2)
g=g/g.sum()
smooth=filt(filt(dem,g,0).astype(dem.dtype),g,1).astype(dem.dtype).astype(float)
dx=filt(filt(smooth,[-1,0,1],1),[1,2,1],0)/240
dy=filt(filt(smooth,[-1,0,1],0),[1,2,1],1)/240
twi=np.clip(np.log(60/np.maximum(.001,np.hypot(dx,dy))),0,20)
with (ROOT/"datasets/wells_and_targets/mapped_wells_metadata.csv").open() as file:
    meta={r["well_id"]:r for r in csv.DictReader(file)}
ij=tuple(np.array([int(meta[w][key]) for w in ids]) for key in ("grid_row","grid_col"))
X=np.column_stack((dem[ij],twi[ij]))
xy=np.array([[float(meta[w][key]) for key in ("utm_x","utm_y")] for w in ids])
D=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
y=truth[:,-1]
names=("final_day_fold_mean","ridge","regression_kriging","static_mlp")
pred={name: np.full((5,len(ids)),np.nan) for name in names}
def scale(train,test):
    center=X[train].mean(0)
    sd=X[train].std(0)
    sd[sd==0]=1
    return (X[train]-center)/sd,(X[test]-center)/sd

def ridge(train,test,alpha):
    a,b=scale(train,test)
    weights=np.linalg.solve(a.T@a/len(train)+alpha*np.eye(2),a.T@(y[train]-y[train].mean())/len(train))
    return y[train].mean()+b@weights

fit_log=[]
for fold in frozen["folds"]:
    train=np.array([ids.index(w) for w in fold["train"]])
    test=np.array([ids.index(w) for w in fold["test"]])
    assert not np.intersect1d(train,test).size
    grid=[.01,.1,1.,10.,100.]
    cv=[np.mean([(ridge(train[train!=i],[i],alpha)[0]-y[i])**2 for i in train]) for alpha in grid]
    alpha=min(zip(cv,grid),key=lambda pair:(pair[0],-pair[1]))[1]
    pred["ridge"][:,test]=ridge(train,test,alpha)
    pred["final_day_fold_mean"][:,test]=y[train].mean()
    residual=y[train]-ridge(train,train,alpha)
    K=.8*np.exp(-D[np.ix_(train,train)]/5000)+.2*np.eye(len(train))
    system=np.block([[K,np.ones((len(train),1))],[np.ones((1,len(train))),np.zeros((1,1))]])
    cov=.8*np.exp(-D[np.ix_(train,test)]/5000)
    weights=np.linalg.solve(system,np.vstack((cov,np.ones(len(test)))))[:-1]
    assert np.allclose(weights.sum(axis=0),1)
    pred["regression_kriging"][:,test]=pred["ridge"][:,test]+residual@weights
    fit_log.append(dict(fold=fold["fold"],alpha=alpha,inner_mse=cv,kriging_condition=float(np.linalg.cond(system)),
                        max_abs_weight=float(abs(weights).max())))
    a,b=scale(train,test)
    mean=y[train].mean()
    sd=y[train].std()
    target=(y[train]-mean)/sd
    for j,seed in enumerate(seeds):
        rng=np.random.default_rng(seed)
        W,V=rng.normal(0,.2,(2,2)),rng.normal(0,.2,2)
        bias,offset=np.zeros(2),0.
        for _ in range(1000):
            h=np.tanh(a@W+bias)
            e=2*(h@V+offset-target)/len(train)
            back=e[:,None]*V*(1-h*h)
            W-=.03*(a.T@back+.2*W)
            V-=.03*(h.T@e+.2*V)
            bias-=.03*back.sum(0)
            offset-=.03*e.sum()
        pred["static_mlp"][j,test]=mean+sd*(np.tanh(b@W+bias)@V+offset)
nearest=np.broadcast_to(np.load(RUN/"nearest_well.npy"),raw.shape[:2])
diagnostics["baselines"]={}
rows=[]
for name,a in pred.items():
    assert np.isfinite(a).all()
    err=a-y
    diagnostics["baselines"][name]=dict(rmse=summarize(rmse(err,axis=1)),
        mae=summarize(abs(err).mean(1)),bias=summarize(err.mean(1)),
        r2=summarize(1-(err**2).mean(1)/y.var()),paired_vs_nearest=compare(y,a,nearest))
    rows += [dict(model=name,seed=seed,well=w,predicted_m=a[j,i],target_m=y[i])
             for j,seed in enumerate(seeds) for i,w in enumerate(ids)]
save_csv("baseline_predictions",rows)
diagnostics["fit_log"]=fit_log
(OUT/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+"\n")
