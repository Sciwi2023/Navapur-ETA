"""Learn slow days and profile reliability only from the training portion of each fold."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from .refined import latent, table
from .adaptive import blocks, derived
from .backlog import build,attach

def temporal_design(x,variant):
    x=x.copy()
    x['length']=x.eu+.38*x.cross-.16
    m=x.minute
    x['dinner']=((m>=1140)&(m<1320)).astype(float)
    x['lunch']=((m>=720)&(m<840)).astype(float)
    x['morning']=(m<660).astype(float)
    x['evening']=(m>=1020).astype(float)
    x['weekend']=(x.dow>=5).astype(int)
    x['block']=np.select([m<420,m<660,m<960,m<1080,m<1320],[0,1,2,3,4],default=5)
    x['slot']=((m+15)//30)%48
    x['section']=((m+45)//90)%16
    x['nz']=((m<300)|(m>=1380)).astype(int)
    initial=blocks(x,1)
    groups={}
    def term(n,key,sd,v=1.):
        if key not in groups:
            fields=key.split()
            groups[key]=pd.factorize(x[key] if len(fields)==1 else pd.MultiIndex.from_frame(x[fields]))[0]
        return n,groups[key],sd*np.broadcast_to(v,len(x)).astype(float)
    A,B,C,D,E=initial
    A.extend([term('mealSize','restaurant',.47,x.peakmeal*(x['items']-2.2)),
              term('busyMeal','restaurant',.7,x.peakmeal*x.queue),
              term('cuisineTime','cuisine hour',.52),
              term('previous','partner vehicle',.31,x.approach*(x.prevrid<120)),
              term('profileShift','av block',1.02),
              term('ratingShift','rid block',.54),
              term('pickupPeak','restaurant',.68,x.dinner),
              term('clockAdd','partner hour',.38),
              term('extraItems','partner',.24,(x['items']-2.3)**2/5),
              term('pickupShift','restaurant block',.49),
              term('shortWait','partner',1.5,x.prevrestaurant<8),
              term('unitWait','partner',1.,x.prevrestaurant<20)])
    B.extend([term('profilePace','av block',.22),term('ratingPace','rid block',.128),
              term('crossTraffic','vehicle hour',.054,x.cross),
              term('lunchTime','av',.105,x.lunch),term('dinnerTime','av',.11,x.dinner)])
    C.extend([term('vehicleDate','day vehicle',.016)])
    D.extend([term('peakTraffic','weekend hour',.024),term('movingTraffic','slot',.078)])
    # The extra terms below receive covariates from the preliminary fit.
    dynamic=[term('wetPace','av',.28),term('wetRider','rid',.11),
             term('wetTraffic','hour',.040),term('wetPickup','restaurant',1.03),
             term('wetBase','partner',1.4),term('wetVehicle','vehicle',1.5),
             term('wetCross','partner',1.35),term('wetDayPart','hour',.68)]
    scales=dict(dest=2.45,riderAdd=1.1,orig=.22,end=.20,link=.12,local=.13,cell1=.18,cell2=.10,
                venueMeal=1.27,extra=.35,phase=.54,week=.59,dayAdd=.76,salience=.42,busy=.41,
                venueQueue=.79,hourDay=.5,day=.82,hour=.72,dow=.45,more=.94)
    if variant==2:
        scales.update(dest=2.85,orig=.36,end=.32,link=.21,local=.20,cell1=.24,cell2=.2,week=.33,dayAdd=1.65,
                      profilePace=1.65,phase=.7,ratingPace=.4,riderAdd=.7,venueMeal=1.62,salience=.32,
                      profileShift=.72,busy=.27,mealSize=.55,wetPace=.73)
    if variant==3:
        # Tighten geographically sparse interactions. Most of the trip length
        # already comes from the inferred barrier and paths across it.
        scales.update(dest=2.5,orig=.06,end=.07,link=.015,local=.04,cell1=.06,cell2=.03,
                      week=.17,dayAdd=1.45,profilePace=1.5,phase=.46,ratingPace=.63,
                      riderAdd=1.28,venueMeal=1.40,salience=.16,profileShift=.96,
                      busy=.21,mealSize=.39,extra=.18,venueQueue=.38,more=.6,
                      pickupShift=.55,busyMeal=.38,clockAdd=.55,ratingShift=.68,
                      hourDay=.32,vehicleDate=.5,phaseAdd=.69)
        for nm in ['twilight','harmony','twice','doublecos']:
            scales['pace_'+nm]=.8
            scales['level_'+nm]=.58
    fixed=[[(n,k,v*scales.get(n,1)) for n,k,v in b] for b in (A,B,C,D,E)]
    return x,fixed,dynamic

def make_table(x,fixed,dynamic,tr,q,y,variant,earlier):
    # Preliminary date cost distinguishes broad regimes even when some trips are extremely slow.
    initial,r=latent(x,fixed,tr,np.arange(len(x)) if variant>1 else tr,y,iterations=6)
    costs=initial['dayFactor'][tr] if variant>1 else initial['dayFactor']
    d=x.day.values.astype(int)
    avg=np.bincount(d[tr],costs,minlength=d.max()+1)/np.maximum(1,np.bincount(d[tr],minlength=d.max()+1))
    slow=(avg[d]>1.18).astype(float)
    terms=[b.copy() for b in fixed]
    for i,(n,k,v) in enumerate(dynamic):
        mod=slow*x.cross.to_numpy() if n=='wetCross' else slow
        terms[1 if i<2 else 3 if i==2 else 0].append((n,k,v*mod))
    if variant>1:
        group=x.rid.values[tr].astype(int)
        size=np.bincount(group)
        spread=(np.bincount(group,weights=np.abs(r))+5*3.2)/(size+5)
        precision=np.clip((3.35/spread[group])**1.65,.17,1.32)
        for name,key,coef,value in [
            ('foodLoad','partner',.67,earlier.restaurantSize15),
            ('turnaround','partner',.8,earlier.restaurantN8),
            ('offset','vehicle',.25,np.minimum(6,earlier.returnKm)),
            ('incoming','partner',.15,earlier.backtrack),
            ('volume','partner',.04,earlier.partnerN20)]:
            terms[0].append((name,pd.factorize(x[key])[0],coef*np.asarray(value,dtype=float)))
        if variant==3:
            distance=np.maximum(0.,initial['ride'][tr])
            precision=np.clip((3.12/spread[group])**1.95,.10,1.60)
            precision*=np.clip((4.8/(2.7+.11*distance))**.67,.38,1.35)
        result=table(x,terms,tr,q,y,precision,iterations=29 if variant==3 else 19)
        extra=attach(result,earlier,initial)
        result=result.join(extra.add_prefix('prior_'))
    else:
        result=table(x,terms,tr,q,y)
    result['slowDay']=slow[q]
    return result

def fit_tables(x,tr,q,y,variant):
    x,fixed,dynamic=temporal_design(x,variant)
    fold=KFold(5,shuffle=True,random_state={1:1776,2:431,3:5791}[variant])
    earlier=build(x) if variant>1 else None
    def work(i,j):return make_table(x,fixed,dynamic,i,j,y,variant,earlier)
    a=pd.concat([work(tr[i],tr[j]) for i,j in fold.split(tr)]).loc[tr]
    return a,work(tr,q)

def predictors(frame,h):
    z=derived(frame,h)
    for name in ('slowDay','wetPace','wetRider','wetTraffic','wetPickup','wetBase','wetVehicle','wetCross','wetDayPart',
        'profilePace','profileShift','ratingPace','vehicleDate','ratingShift','pickupShift','previous','mealSize','busyMeal','crossTraffic','clockAdd','extraItems','unitWait','shortWait','cuisineTime'):
        z[name]=frame[name]
    z['service']=z.prep-z.dest-z.riderAdd-frame.vehicleAdd-z.dayAdd-z.timeAdd-z.pick-z.idle
    z['travel']=z.roadCost*(z.x_eu+.38*z.x_cross)
    z['offPeak']=z.travel/(z.timeFactor*z.dayFactor)
    z['past']=z.ridgap1-z.ridprevlen1*z.roadCost-z.service
    z['slack']=z.past-z.pickupEffort
    z['impact']=z.service-z.pickupEffort
    z['arrive2']=z.x_minute+z.service
    z['delayRisk']=z.travel*z.ridspread
    z['spreadShift']=z.ridspread/(1+z.roadCost)
    z['shiftCost2']=z.profilePace*z.duration
    z['costSlow']=z.wetPace*z.duration
    z['pickupAvg']=z.service-z.busy-z.venueMeal-z.queue-z.venueQueue
    z['queueAdj']=z.x_prevrestaurant-z.pickupAvg
    z['idleAdj']=z.ridgap1-z.service-z.travel
    z['nuisance']=z.riderAdd+z.pick+z.sleep+z.early
    z['norm']=4+.14*z.travel+.07*z.service
    added=[k for k in frame if k.startswith('prior_')]
    if added:
        z=z.join(frame[added+['foodLoad','turnaround','offset','incoming','volume']])
    return z

def train(a,b,h,y,variant):
    z,t=predictors(a,h),predictors(b,h)
    reg=HistGradientBoostingRegressor(learning_rate=.058,max_iter=335 if variant==1 else 395,max_leaf_nodes=42 if variant==1 else 31,min_samples_leaf=42,
              l2_regularization=22,max_features=.70,early_stopping=False,random_state=1703+variant)
    reg.fit(z,(y[a.index]-a.pred.to_numpy())/z.norm.to_numpy())
    return b.pred.to_numpy()+t.norm.to_numpy()*reg.predict(t)
