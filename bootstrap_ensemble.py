from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

p=argparse.ArgumentParser()
p.add_argument('--n-bootstrap',type=int,default=10000)
a=p.parse_args()
base=pd.read_csv('outputs/multimodal_fusion_reproduction/reproduction_predictions.csv')
meta=pd.read_csv('outputs/multimodal_fusion_densenet/fusion_predictions.csv')
d=base.merge(meta[['isic_id','LR','XGBoost','CatBoost','target','patient_id']],on='isic_id',validate='one_to_one',suffixes=('','_meta'))
assert len(d)==len(base)==71164 and d.target.sum()==83 and d.patient_id.nunique()==207
assert (d.target==d.target_meta).all() and (d.patient_id==d.patient_id_meta).all()
cols=['LR','XGBoost','DenseNet_only','EfficientNetV2_only']
assert np.isfinite(d[cols+['CatBoost']].to_numpy()).all()
d['ensemble']=sum(w*d[c].rank(pct=True) for c,w in zip(cols,[.392,.168,.176,.264]))
y=d.target.to_numpy()
s=d[['ensemble','CatBoost','EfficientNetV2_only']].to_numpy()
def pauc(y,s):
    return .02+(roc_auc_score(1-y,-s,max_fpr=.2)-.5)*.36
observed=np.array([pauc(y,x) for x in s.T])
print('Observed pAUC:',observed,flush=True)
assert abs(observed[0]-.165274)<1e-5 and abs(observed[1]-.1503)<.00015 and abs(observed[2]-.139354)<1e-5, 'Unexpected baseline scores; check prediction sources.'
groups=list(d.groupby('patient_id',sort=False).indices.values())
rng=np.random.default_rng(42)
# Keep fixed validation-cohort ensemble ranks; resample paired final scores.
results=[]
while len(results)<a.n_bootstrap:
    idx=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
    yy=y[idx]
    if np.unique(yy).size<2: continue
    values=np.array([pauc(yy,x[idx]) for x in s.T])
    results.append(values)
    if len(results)%500==0: print(f'{len(results)}/{a.n_bootstrap}',flush=True)
r=np.array(results)
out=Path('outputs/bootstrap_ensemble');out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(r,columns=['ensemble','CatBoost','EfficientNetV2']).to_csv(out/'bootstrap_scores.csv',index=False)
rows=[]
for j,name in enumerate(['CatBoost','EfficientNetV2'],1):
    delta=r[:,0]-r[:,j]; lo,hi=np.percentile(delta,[2.5,97.5]); slo,shi=np.percentile(delta,[1.25,98.75])
    rows.append(dict(comparison='Ensemble vs '+name,ensemble_pauc=observed[0],individual_pauc=observed[j],difference=observed[0]-observed[j],ci95_low=lo,ci95_high=hi,bonferroni_ci97_5_low=slo,bonferroni_ci97_5_high=shi))
summary=pd.DataFrame(rows);summary.to_csv(out/'summary.csv',index=False)
print(summary.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
