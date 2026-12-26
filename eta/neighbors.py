"""Local calibration using residuals of the training folds and input attributes."""
import numpy as np
from scipy.spatial import cKDTree

def neighborhood(a,b,x,y):
    def uncertainty(t):
        return (3+.1*t.ride+.38*t.x_eu*(t.ridspread-4).clip(0,4)).to_numpy()
    def coords(t):
        return np.column_stack([(t.x_rlat-16.5)*111,(t.x_rlon-75.04)*106,t.x_minute,t.x_day])
    train=coords(a)
    query=coords(b)
    rid=x.rid.to_numpy()
    errors=(y[a.index]-a.pred.to_numpy())/uncertainty(a)
    errors=np.r_[errors,0.]
    def fitted(bands,k=64):
        # Far-apart group coordinates guarantee that only the same profile is used.
        u=np.column_stack([rid[a.index]*99.,train/np.asarray(bands)])
        v=np.column_stack([rid[b.index]*99.,query/np.asarray(bands)])
        d,i=cKDTree(u).query(v,k,distance_upper_bound=3.)
        weights=np.exp(-.5*d**2)
        # Six pseudo-neighbors with zero residual stabilize sparse neighborhoods.
        return ((weights*errors[i]).sum(axis=1)/(6.+weights.sum(axis=1)))*uncertainty(b)
    by_time=fitted([5.,5.,75.,np.inf])
    by_date=fitted([3.,3.,np.inf,14.])
    by_place=fitted([1.5,1.5,np.inf,np.inf])
    return by_time,by_date,by_place

def correction(a,b,x,y):
    by_time,by_date,by_place=neighborhood(a,b,x,y)
    # Blend a clock-based correction and a date-based correction with a
    # smooth transition based on training-only profile error.
    noisy=np.clip((b.ridspread.to_numpy()-3.8)/1.0,0,1)
    common=.48*by_time+.095*by_place
    variable=.38*by_date+.23*by_place+.05*by_time
    return (1-noisy)*common+noisy*variable
