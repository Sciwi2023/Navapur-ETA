import numpy as np
import pandas as pd
def history(x):
    out={}
    def dist(a,b,c,d):return np.hypot((a-c)*111.2,(b-d)*106.7)
    clock=x.clock.to_numpy()
    for group in ['rid','av','restaurant']:
        windows=[10,15,20,30,60] if group=='restaurant' else [60,180]
        stats={f'count{w}':np.zeros(len(x)) for w in windows}
        if group!='restaurant':
            for j in [1,2]:
                for k in ['gap','fromdrop','fromshop','prevlen','prevdist','approach','prevcross','previtems']:
                    stats[k+str(j)]=np.full(len(x),np.nan)
        for ix in x.groupby(group,sort=False).indices.values():
            order=ix[np.argsort(clock[ix],kind='stable')]
            times=clock[order]
            pos=times.searchsorted(times)
            for w in windows:
                stats[f'count{w}'][order]=pos-times.searchsorted(times-w)
            if group=='restaurant':continue
            for j in [1,2]:
                dest=order[pos>=j]; prev=order[pos[pos>=j]-j]
                def add(k,val):stats[k+str(j)][dest]=val
                add('gap',np.minimum(600,clock[dest]-clock[prev]))
                add('fromdrop',dist(x.rlat.values[dest],x.rlon.values[dest],x.dlat.values[prev],x.dlon.values[prev]))
                add('fromshop',dist(x.rlat.values[dest],x.rlon.values[dest],x.rlat.values[prev],x.rlon.values[prev]))
                add('prevlen',x.length.values[prev]); add('prevdist',x.dist.values[prev])
                add('approach',(x.roffset.values[dest]*x.doffset.values[prev]<0).astype(int))
                add('prevcross',x.cross.values[prev]);add('previtems',x['items'].values[prev])
        out.update({group+k:v for k,v in stats.items()})
    return pd.DataFrame(out).astype('float32')
