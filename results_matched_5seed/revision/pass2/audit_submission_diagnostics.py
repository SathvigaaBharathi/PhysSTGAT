import numpy as n,pandas as p,rasterio as r,json
from scipy.stats import rankdata
from pathlib import Path
D=Path('results_matched_5seed')
meta=p.read_csv('datasets/wells_and_targets/mapped_wells_metadata.csv')
z=n.load('datasets/tensors_and_params/mangalagiri_hydro_params.npz'); sy=z['sy']; H,W=sy.shape
with r.open('datasets/rasters/real_mangalagiri_soilgrids.tif') as f:
 a=f.read(out_shape=(2,H,W)); b=f.read(out_shape=(2,H,W),resampling=r.enums.Resampling.bilinear)
xy=meta[['grid_row','grid_col']].to_numpy()
fold=json.load(open(D/'frozen_folds.json')); ids=fold['station_order']
y=n.load(D/'targets.npy'); pr=n.load(D/'preds_raw.npy')[:,:,-1]
for mask in [n.all(a==255,axis=0),n.all(b==255,axis=0),n.any(b>100,axis=0)]:
 print('mask',mask.sum())
 for w in [11,50]:
  patches=[mask[i:i+w,j:j+w].any() for i,j in [(n.clip(rr-w//2,0,H-w),n.clip(cc-w//2,0,W-w)) for rr,cc in xy]]
  print('stations',w,sum(patches))
 maps=n.stack([n.load(D/f'basin_day29_seed{s}.npy') for s in range(42,47)])
 print('map',maps[:,mask].mean(),maps[:,~mask].mean())
 count=0
 for s in range(42,47):
  for ff in fold['folds']:
   train=xy[[ids.index(k) for k in ff['train']]]
   bg=[(i,j) for i in range(0,H-49,50) for j in range(0,W-49,50) if not n.any((train[:,0]>=i)&(train[:,0]<i+50)&(train[:,1]>=j)&(train[:,1]<j+50))]
   rng=n.random.default_rng(s)
   for _ in range(20):
    chosen=rng.choice(len(bg),15,replace=False)
    count+=sum(mask[bg[k][0]:bg[k][0]+50,bg[k][1]:bg[k][1]+50].any() for k in chosen)
    rng.permutation(len(train)*2+15)
 print('bg',count)
print('sy median',n.median(sy),'storage ratio',n.min((y[:,0]-y[:,-1])*sy[tuple(xy.T)]/.005203),n.max((y[:,0]-y[:,-1])*sy[tuple(xy.T)]/.005203))
print('bias shift',n.mean([y[[ids.index(k) for k in ff['train']]].mean()-y[[ids.index(k) for k in ff['train']],-1].mean() for ff in fold['folds']]))
idx=n.random.default_rng(420).integers(0,15,(50000,15))
x=pr[:,idx]; t=y[idx,-1]
def corr(x,t):
 x=x-x.mean(-1,keepdims=True); t=t-t.mean(-1,keepdims=True)
 return (x*t).sum(-1)/n.sqrt((x*x).sum(-1)*(t*t).sum(-1))
print('CI',n.quantile(corr(x,t).mean(0),[.025,.975]),n.quantile(corr(rankdata(x,axis=-1),rankdata(t,axis=-1)).mean(0),[.025,.975]))
j=json.load(open(D/'revision/pass1/results.json'))
print([(r['fold'],r['ridge_alpha']) for r in j['kriging_fits'] if r['range_km']==5])
