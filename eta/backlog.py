"""Compute earlier pickup loads and displacement using only preceding order inputs."""
import pandas as pd
import numpy as np

def build(x):
    clock=x.clock.to_numpy()
    n=len(x)
    out={}
    for key in ['rid','restaurant','partner','av']:
        prev=np.full(n,-1,dtype=int)
        lag=np.full(n,999.)
        wins={'rid':[60,180],'restaurant':[5,8,12,15,20,25,30,45,60],'partner':[20,60],'av':[120]}[key]
        counts={w:np.zeros(n) for w in wins}
        load={w:np.zeros(n) for w in wins}
        for ids in x.groupby(key,sort=False).indices.values():
            ix=ids[np.argsort(clock[ids],kind='stable')]
            time=clock[ix]
            pos=time.searchsorted(time)
            earlier=pos>0
            prev[ix[earlier]]=ix[pos[earlier]-1]
            lag[ix[earlier]]=time[earlier]-time[pos[earlier]-1]
            size=x['items'].to_numpy()[ix] if key=='restaurant' else x.eu.to_numpy()[ix]
            sums=np.r_[0.,size.cumsum(dtype=float)]
            for w in wins:
                start=time.searchsorted(time-w)
                counts[w][ix]=pos-start
                load[w][ix]=sums[pos]-sums[start]
        for w in wins:
            out[key+'N'+str(w)]=counts[w]
            out[key+'Size'+str(w)]=load[w]
        if key in ['partner','av']: continue
        out[key+'Prev']=prev
        out[key+'Lag']=np.minimum(lag,900)
        if key=='restaurant':
            out['lastMeal']=np.where(lag<60,x['items'].values[prev],0)
            continue
        def length(a,b,c,d):return np.hypot(111.2*(a-c),106.7*(b-d))
        x1,y1=x.rlat.values,x.rlon.values
        x2,y2=x.dlat.values[prev],x.dlon.values[prev]
        direct=length(x1,y1,x2,y2)
        crossing=x.roffset.values*x.doffset.values[prev]<0
        detour=np.minimum.reduce([length(x1,y1,lat,lon)+length(x2,y2,lat,lon) for lat,lon in
                              [(16.4445,75.0472),(16.5256,75.0526),(16.5992,75.038)]])
        out['returnKm']=np.where(lag<300,np.where(crossing,detour+.4,direct),0.)
        out['backtrack']=np.where(lag<300,np.maximum(0,out['returnKm']-direct),0.)
    return pd.DataFrame(out)

def attach(frame,history,preliminary):
    h=history.loc[frame.index]
    a=h.ridPrev.to_numpy()
    b=h.restaurantPrev.to_numpy()
    use=[name for name in h if not name.endswith('Prev')]
    out=h[use].copy()
    last=np.where(a>=0,preliminary['pred'][a],0.)
    out['priorETA']=np.where(h.ridLag<=300,last,0.)
    out['priorDelay']=np.where(h.ridLag<=300,preliminary['prep'][a],0.)
    out['gapETA']=h.ridLag-last
    prevService=preliminary['prep'][b]-preliminary['dest'][b]-preliminary['riderAdd'][b]
    out['priorQueue']=np.where(h.restaurantLag<90,prevService,0.)
    out['queueOverlap']=np.maximum(0,out.priorQueue-h.restaurantLag)
    service=frame.prep-frame.pick-frame.dest-frame.riderAdd-frame.dayAdd-frame.idle
    out['gapFood']=out.gapETA+service
    out['returnTime']=h.returnKm*frame.roadCost
    out['relocation']=out.returnTime-service
    out['wait']=out.relocation-np.minimum(0,out.gapETA)
    out['priorDistance']=out.returnTime+out.priorETA-h.ridLag
    out['workload']=out.restaurantN15*service
    out['mealDemand']=out.restaurantSize20+frame.x_items
    return out.astype('float32')
