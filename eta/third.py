"""Alternative fit with shrinkage of rare route effects and distance-scaled corrections."""
from .adaptive import blocks,derived
from .refined import crossfit
from sklearn.ensemble import HistGradientBoostingRegressor
import numpy as np
import pandas as pd

def third(x,h,tr,q,y):
    x=x.copy()
    x['length']=x.eu+.41*x.cross-.18
    x['window']=((x.minute+5)//15)
    x['shift']=np.select([x.minute<450,x.minute<660,x.minute<960,x.minute<1080,x.minute<1320],[0,1,2,3,4],default=5)
    x['weekday']=(x.dow>=5).astype(int)
    A,B,C,D,E=blocks(x,1)
    def term(n,key,sd,v=1.):
        group=pd.factorize(pd.MultiIndex.from_frame(x[key.split()]))[0]
        return n,group,sd*np.broadcast_to(v,len(x)).astype(float)
    A.extend([term('mealSize','cuisine',.85,x.peakmeal*(x['items']-2.3)),
              term('rushLoad','restaurant',.85,x.peakmeal*x.queue),
              term('restaurantShift','restaurant shift',.69),
              term('previous','partner vehicle',.21,x.approach*(x.prevrid<120)),
              term('profileShift','av shift',1.26),
              term('clockAdd','partner hour',.58),
              term('extraItems','partner',.34,(x['items']-2.3)**2/5)])
    B.extend([term('profilePace','av shift',.31),
              term('ratingPace','rid shift',.15),term('crossTraffic','vehicle hour',.085,x.cross)])
    C.extend([term('vehicleDate','day vehicle',.023)])
    D.extend([term('peakTraffic','weekday hour',.026),term('rollingTraffic','window',.045)])
    scales=dict(dest=2.,riderAdd=1.3,orig=.49,end=.53,link=.24,local=.22,cell1=.24,cell2=.24,venueMeal=1.2,
                extra=.52,phase=.52,week=.82,dayAdd=1.35,salience=.5,busy=.5,venueQueue=.68)
    terms=[[(n,k,v*scales.get(n,1.)) for n,k,v in b] for b in (A,B,C,D,E)]
    a,b=crossfit(x,terms,tr,q,y,seed=31415)
    def predictors(frame):
        z=derived(frame,h)
        for name in ('profilePace','profileShift','ratingPace','vehicleDate','restaurantShift','previous','mealSize','rushLoad','crossTraffic','clockAdd','peakTraffic','rollingTraffic','extraItems'):
            z[name]=frame[name]
        z['exposureRisk']=z.ridspread*z.duration/(1+z.pace)
        z['shiftCost2']=z.profilePace*z.duration
        z['rushCost2']=z.ride*(z.timeFactor-1)
        z['service']=z.prep-z.dest-z.riderAdd-frame.vehicleAdd-z.dayAdd-z.timeAdd-z.pick
        z['travel']=z.roadCost*(z.x_eu+.41*z.x_cross)
        z['prior']=z.travel+z.service
        z['conflict']=z.ridgap1-z.ridprevlen1*z.roadCost-z.service
        z['delayRisk']=z.travel*z.ridspread
        z['scaleCorrection']=5+.16*z.travel+.09*z.service
        return z
    z,t=predictors(a),predictors(b)
    reg=HistGradientBoostingRegressor(learning_rate=.06,max_iter=310,max_leaf_nodes=37,min_samples_leaf=48,
            l2_regularization=24,max_features=.74,early_stopping=False,random_state=703)
    reg.fit(z,(y[tr]-a.pred.to_numpy())/z.scaleCorrection.to_numpy())
    return b.pred.to_numpy()+t.scaleCorrection.to_numpy()*reg.predict(t)
