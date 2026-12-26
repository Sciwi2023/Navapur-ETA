"""Alternate structural fit with pickup geography and shifts at the profile level."""
import numpy as np
import pandas as pd
from .temporal import temporal_design,make_table
from .backlog import build

def local_model(x,tr,q,y):
    x,fixed,dynamic=temporal_design(x,3)
    scale=dict(busy=.36,salience=.25,more=.65,mealSize=.45,pickupPeak=.42,
      pickupShift=.42,busyMeal=.48,venueMeal=1.,phaseAdd=.58,profileShift=.55,
      ratingShift=.34,ratingPace=.6,phase=.6,week=.74,profilePace=.85,
      venueQueue=.35,extra=.36,orig=.6,link=.2,local=.7,dayAdd=1.1)
    fixed=[[(n,k,v*scale.get(n,1.)) for n,k,v in b] for b in fixed]
    def part(name,key,sd,multiplier=1):
        ids=pd.factorize(pd.MultiIndex.from_frame(x[key.split()]))[0]
        return name,ids,np.broadcast_to(np.asarray(multiplier,dtype=float)*sd,len(x)).copy()
    m=x.minute
    x['local_period']=((m+25)//120)
    x['early_period']=((m+100)//205)
    x['band']=((m+30)//60)%24
    x['fortnight']=(x.day+3)//14
    x['westbank']=(x.roffset>0).astype(int)
    x['zoneNS']=np.floor((x.rlat-16.5)*22)
    x['zoneEW']=np.floor((x.rlon-75.04)*22)
    for k,axis in [('lat',np.clip((x.rlat-16.52)*15,-2.3,2.3)),('lon',np.clip((x.rlon-75.04)*16,-2.3,2.3))]:
        fixed[1].append(part(k+'Pace','rid',.14,axis))
        fixed[0].append(part(k+'Delay','rid',.53,axis))
    fixed[1].extend([part('sidePace','rid westbank',.105),
                     part('shiftByProfile','rid early_period',.19),
                     part('paceLocal','rid zoneNS zoneEW',.12),
                     part('paceBand','rid local_period',.16),
                     part('riderDate','rid fortnight',.074)])
    fixed[0].extend([part('pickLocal','rid zoneNS zoneEW',.51),
                     part('vehicleLunch','vehicle band',.35),
                     part('shiftOffset','rid local_period',.78)])
    result=make_table(x,fixed,dynamic,tr,q,y,3,build(x))
    return result.pred.to_numpy(dtype=float)


def blend(b,combined,regional):
    risk=np.clip((b.ridspread.to_numpy(dtype=float)-3.1)/2.25,0.,1.)
    delta=regional-b.pred.to_numpy(dtype=float)
    return np.maximum(0.,combined+np.clip((.22-.08*risk)*delta,-1.4,1.4))

def adjust(x,tr,q,y,b,combined):
    return blend(b,combined,local_model(x,tr,q,y))
