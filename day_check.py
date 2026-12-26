"""Reweight whole dates for a paired sensitivity check, keeping both models fixed."""
import numpy as np
import pandas as pd

def by_date(seed,day,actual,v8,v9):
    t=pd.DataFrame({'day':np.asarray(day,dtype=int),'n':1,
                    'sq8':(v8-actual)**2,'sq9':(v9-actual)**2})
    d=t.groupby('day',sort=True).sum()
    # Re-sample whole days rather than treating orders on a day as independent.
    rng=np.random.default_rng(14703)
    choose=rng.integers(len(d),size=(5000,len(d)))
    counts,e8,e9=d.to_numpy()[choose].sum(axis=1).T
    gain=np.sqrt(e8/counts)-np.sqrt(e9/counts)
    lo,mid,hi=np.percentile(gain,[2.5,50,97.5])
    return dict(seed=seed,days=len(d),days_lower_squared_error=int((d.sq9<d.sq8).sum()),
                p025_minutes=lo,median_minutes=mid,p975_minutes=hi)
