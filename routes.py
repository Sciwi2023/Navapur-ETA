"""Reproduce the route discovery separately from the full model.

Two matched tree regressors differ only in the two additional route attributes.
The fitted curve uses labels from the fitting partition only.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import run
from sklearn.ensemble import HistGradientBoostingRegressor
import numpy as np
import pandas as pd

def measure(f,y,seed):
    tr,va=run.train_test_split(np.arange(len(y)),test_size=.2,random_state=seed)
    x=run.prepare(f,run.calibrate(f,tr,y))
    cols='partner day dow minute dist dx dy rlat rlon dlat dlon items value unitvalue age vehicle rr vr cuisine payment queue prevrestaurant'.split()
    scores={}
    for mode,columns in [('direct',cols),('route',cols+['cross','eu'])]:
        model=HistGradientBoostingRegressor(max_iter=285,max_leaf_nodes=31,learning_rate=.075,
              min_samples_leaf=35,l2_regularization=6.,early_stopping=False,random_state=801)
        model.fit(x[columns].iloc[tr],y[tr])
        scores[mode]=model.predict(x[columns].iloc[va])
    sample=x.iloc[va]
    cross=sample.cross.to_numpy()==1
    distance=sample.dist.to_numpy()
    rows=[]
    for label,mask in [('All',np.ones(len(va),bool)),('Same side',~cross),('Opposite sides',cross)]:
        baseline=run.rmse(y[va][mask],scores['direct'][mask])
        improved=run.rmse(y[va][mask],scores['route'][mask])
        rows.append(dict(seed=seed,group=label,orders=mask.sum(),direct_RMSE=baseline,route_RMSE=improved,
                         reduction_pct=100*(1-improved/baseline)))
    groups=[]
    for lo,hi in [(0,1),(1,2),(2,3),(3,4),(4,6),(6,9)]:
        for flag,label in [(False,'Same side'),(True,'Opposite sides')]:
            mask=(cross==flag)&(distance>lo)&(distance<=hi)
            if not mask.any():continue
            groups.append(dict(seed=seed,lower_km=lo,upper_km=hi,group=label,orders=mask.sum(),
                actual_mean=y[va][mask].mean(),actual_median=np.median(y[va][mask]),
                direct_mean_km=distance[mask].mean(),estimated_route_mean_km=sample.eu.to_numpy()[mask].mean()))
    return rows,groups

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('dataset.zip'))
    parser.add_argument('--out',type=Path,default=Path('outputs'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as tmp:
        path=run.package_data(args.data,Path(tmp))
        f,y,_=run.load(path)
    results=[];bins=[]
    for seed in run.SEEDS:
        rows,groups=measure(f,y,seed)
        print(rows[0],flush=True)
        results.extend(rows);bins.extend(groups)
    pd.DataFrame(results).to_csv(args.out/'route_test.csv',index=False,float_format='%.6f')
    pd.DataFrame(bins).to_csv(args.out/'distance_bands.csv',index=False,float_format='%.6f')

if __name__=='__main__':main()
