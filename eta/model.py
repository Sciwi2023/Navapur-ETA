"""Navapur ETA. Mixed-effects backfitting with cross-fitted residual boosting."""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ.setdefault(v,'3')
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.cluster import DBSCAN
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
def rmse(y,p): return np.mean((y-p)**2)**.5

def setup(f):
    x=f.copy()
    x['wk']=x.day//7
    x['seg']=x.minute//30
    x['trip']=pd.factorize(pd.MultiIndex.from_frame(x[['restaurant','cust']]))[0]
    x['av']=pd.factorize(pd.MultiIndex.from_frame(x[['partner','vehicle','age']]))[0]
    x['rw']=pd.factorize(pd.MultiIndex.from_frame(x[['rid','wk']]))[0]
    x['bill']=np.log(x.unitvalue)
    x['long']=np.maximum(0,x.dist-3)
    x['clock']=x.day*1440+x.minute
    x['ridfreq']=x.groupby('rw').dist.transform('size')
    x['dropfreq']=x.groupby('cust').dist.transform('size')
    x['tripfreq']=x.groupby('trip').dist.transform('size')
    for j in [1,2,3]:
        x['peak'+str(j)]=np.exp(-.5*((x.minute-[0,9*60,13*60,19*60][j])/[1,65,55,78][j])**2)
    x['rush']=.58*x.peak1+.48*x.peak2+x.peak3
    for k in ['rlat','rlon','dlat','dlon']:
        x[k]=x.groupby('restaurant' if k[0]=='r' else 'cust')[k].transform('median')
    for k in [0,1]:
        # local route endpoints and coarse direction
        for key in ['r','d','mid']:
            x[key+'cell'+str(k)]=np.floor(x[key+'lat']*80+k*.5)*100000+np.floor(x[key+'lon']*80+k*.5)
    x['west']=np.minimum(x.rlon,x.dlon)
    x['east']=np.maximum(x.rlon,x.dlon)
    x['south']=np.minimum(x.rlat,x.dlat)
    x['north']=np.maximum(x.rlat,x.dlat)
    return x

def make_groups(x):
    # component, prior SD proxy, optional numeric multiplier
    def column(s): return x[s].to_numpy(dtype=float)
    d=column('dist'); u=(d+1)/4
    p=column('rush'); it=column('items')-2.3
    cats={}
    def term(name,group,scale,mod=1):
        if group not in cats:
            fields=group.split()
            cats[group]=pd.factorize(x[fields[0]] if len(fields)==1 else pd.MultiIndex.from_frame(x[fields]))[0]
        return name,cats[group],np.broadcast_to(scale*mod,len(x)).astype(float)
    terms=[term('base','partner',10),term('distance','vehicle',9,d/3),term('prep','cuisine',6),term('size','cuisine',1.3,it),
           term('pay','payment',1.5),term('source','partner vehicle',2,u),term('speed','av',4,u),
           term('rating','rid',3.3,u),term('week','rw',2.6,u),term('riderConst','rid',1.4),
           term('date','day',4,u),term('dayBase','day',1.5),term('traffic','seg',3.5,u),
           term('prepHour','seg',1.8),term('load','day hour',1.0,u),
           term('venue','restaurant',6),term('vp','restaurant partner',1.1),term('busy','restaurant',4,p),
           term('item','restaurant',.6,it),term('drop','cust',3),term('venueDist','restaurant',1.9,d/3),
           term('destDist','cust',1.6,d/3),
           term('region','rcell0 dcell0',2.7,u),term('region2','rcell1 dcell1',2.7,u),
           term('route','trip',6.5,.5+.5*u)]
    return terms

def fit(x,terms,idx,q,y,niter=20):
    # Coordinate descent on penalized group effects. Each update is a closed-form ridge step.
    r=y[idx].astype(float).copy()
    avg=r.mean();r-=avg
    work=[]
    for nm,g,v in terms:
        k=g[idx]; w=v[idx]; dim=g.max()+1
        den=np.bincount(k,weights=w*w,minlength=dim)+25
        work.append([nm,k,w,den,np.zeros(dim)])
    for _ in range(niter):
        for item in work:
            nm,k,w,den,b=item
            r+=w*b[k]
            b[:]=np.bincount(k,weights=w*r,minlength=len(b))/den
            r-=w*b[k]
    out={}
    for (nm,g,v),item in zip(terms,work):
        b=item[-1]
        out[nm]=v[q]*b[g[q]]
    out['pred']=avg+sum(out.values())
    return out,r

