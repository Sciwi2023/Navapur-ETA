import numpy as np
from scipy.special import expit
from scipy import sparse
from scipy.optimize import minimize
from .model import setup, make_groups, fit, KFold

def calibrate(f,train,y):
    # Learn a smooth separation curve from error after controlling for time,
    # rider group and restaurant effects. Only outer training labels are used.
    x=setup(f)
    terms=make_groups(x)
    residual=[]
    for i,j in KFold(5,shuffle=True,random_state=42).split(train):
        out,_=fit(x,terms,train[i],train[j],y,16)
        road=sum(out[k] for k in ['region','region2','route','venueDist','destDist','drop'])
        residual.append(y[train[j]]-out['pred'].astype('float32')+road.astype('float32'))
    x=f.iloc[np.concatenate([train[j] for i,j in KFold(5,shuffle=True,random_state=42).split(train)])]
    e=np.concatenate(residual)
    u=x.dist.values
    y1=(x.rlat.to_numpy(dtype=float)-16.39)*1000;y2=(x.dlat.to_numpy(dtype=float)-16.39)*1000
    r=(x.rlon.to_numpy(dtype=float)-75.04)*1000;d=(x.dlon.to_numpy(dtype=float)-75.04)*1000
    
    v=np.arange(0,261,5)
    val=np.interp(v,[0,30,50,80,100,120,140,160,180,200,220,260],[10,20,15,-10,-8,-6,10,20,23,12,0,-2])
    def interp(y):
     a=np.clip(y/5,0,51.999999);i=a.astype(int)
     return sparse.csr_matrix((np.r_[1-a+i,a-i],(np.tile(np.arange(len(a)),2),np.r_[i,i+1])),shape=(len(a),53))
    A=interp(y1);B=interp(y2)
    dd=np.diff(np.eye(len(v)),2,axis=0)
    for w in [4,1.5,.6,.2]:
     def obj(v):
      a=expit((r-A@v)/w); b=expit((d-B@v)/w)
      cost=np.clip((e-5)/12,-.8,1.8)/(1+(u/5)**2)
      score=(a+b-2*a*b)@cost
      return -score+.32*np.sum((dd@v)**2), (A.T@(cost*(1-2*b)*a*(1-a))+B.T@(cost*(1-2*a)*b*(1-b)))/w+.64*dd.T@(dd@v)
     res=minimize(obj,val,jac=True,method='L-BFGS-B',options={'maxiter':100})
     val=res.x
    return val.round(2)
