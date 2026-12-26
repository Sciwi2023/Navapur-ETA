"""Fit smooth corrections to the out-of-fold base model. Inputs are numeric proxies."""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import warnings
from sklearn.exceptions import ConvergenceWarning

def matrix(v,h,mode):
    x=v.join(h)
    cols="""pace dayFactor timeFactor roadCost baseDelay detour length ride prep x_vehicle x_age x_vr x_partner x_minute
        x_items x_dist x_eu x_cross restaurant rider riderAdd profile week motor dest timeAdd dayAdd
        busy venueMeal queue idle venueQueue ridspread rwspread avspread restaurantspread
        riderr rwerr salience sleep pick early before load30 isCross phase phaseAdd
        ridfromdrop1 ridfromshop1 ridprevlen1 ridapproach1 restaurantcount15 restaurantcount30 ridcount60""".split()
    if mode==3:
        cols+='profilePace profileShift ratingShift ratingPace wetRider wetPace wetPickup prior_returnKm prior_restaurantSize15 prior_ridSize180 previous mealSize extraItems volume'.split()
    if mode==2:
        cols+='riderLunch riderPm startShift endShift relocation mealCost shiftCross firstHalf lastHalf rushMinute'.split()
    z=x[cols].copy()
    z['duration']=x.x_eu*x.baseDelay
    z['service']=x.prep-x.riderAdd-x.dest-x.pick-x.vehicleAdd-x.idle-x.dayAdd
    z['base']=x.restaurant+x.cuisine+x.partner
    z['normal']=x.pace-x.phase-sum(x['pace_'+k] for k in ['twilight','harmony','twice','doublecos'])
    z['price']=np.log1p(x.x_unitvalue)
    z['shift']=np.cos(x.x_minute*np.pi/720)
    z['work']=np.sin(x.x_minute*np.pi/720)
    z['since']=np.log1p(x.ridgap1)
    z['last']=np.log1p(x.x_prevrestaurant)
    z['idle2']=(x.ridgap1>120).astype(float)
    z['weekend']=(x.x_dow>=5).astype(float)
    z['overlap']=np.clip(x.ridgap1-x.ridprevlen1*x.roadCost-20,-40,40)
    z['approach']=np.minimum(50,x.roadCost*x.ridfromdrop1)
    z['load']=z.approach-z.service
    z['spare']=z.overlap-z.approach
    z['partial']=x.x_eu*x.roadCost
    z['weight']=np.log1p(x.ridn)
    z['wcount']=np.log1p(x.rwn)
    z['destcount']=np.log1p(x.custn)
    z['tripcount']=np.log1p(x.tripn)
    z['venuecount']=np.log1p(x.restaurantn)
    z['risk']=x.ridspread*z.duration
    z['time']=np.sin((x.x_minute+z.service)*np.pi/720)
    z['meal']=x.x_minute.between(720,839).astype(float)+2*x.x_minute.between(1140,1319).astype(float)
    z['rare']=np.clip((x.ridspread-4.3)/1.5,0,1)
    z['high']=np.clip((x.riderAdd+2)*-1,0,1)
    z['speedVar']=z.rare*z.duration
    z['sumCost']=x.roadCost*x.ridfromdrop1+x.ride
    z['weekEffect']=x.week*z.duration
    z['shiftEffect']=(x.pace-z.normal)*z.duration
    if mode==3:
        z['free']=x.prior_gapETA.clip(-35,60)
        z['back']=x.prior_returnTime.clip(0,65)
        z['wait']=x.prior_wait.clip(-35,40)
        z['backlog']=x.prior_queueOverlap
        z['available']=x.prior_gapFood.clip(-20,70)
        z['slowShift']=x.wetPace*z.duration
        z['startShift']=x.profilePace*z.duration
        z['income']=x.wetVehicle+x.wetBase+x.wetDayPart
        z['stable']=z.normal-x.profilePace-x.week-x.wetPace-x.ratingPace
        z['direct']=z.stable*z.duration
        z['busyImpact']=z.direct*(x.timeFactor-1)
        z['exposure']=x.ridspread*x.roadCost
        z['rushMeal']=x.venueMeal+x.queue+x.busy
        z['first']=x.prior_ridLag.gt(420).astype(float)
    return z.fillna(0.).to_numpy(np.float32)

def mlp(a,b,h,y,mode,nmodels=4):
    scaler=StandardScaler()
    z=np.clip(scaler.fit_transform(matrix(a,h,mode)),-5,5)
    t=np.clip(scaler.transform(matrix(b,h,mode)),-5,5)
    def scale(v):
        return (3.5+.11*v.ride+.23*v.x_eu*v.ridspread.clip(lower=4).sub(4)).clip(lower=3).values
    target=((y[a.index]-a.pred.values)/scale(a)).astype(np.float32)
    estimates=[]
    with warnings.catch_warnings(),threadpool_limits(limits=1):
        warnings.simplefilter("ignore",ConvergenceWarning)
        for j in range(nmodels):
            model=MLPRegressor(hidden_layer_sizes=(96,48),activation='relu',solver='adam',batch_size=512,
                     learning_rate_init=.0027,alpha=.45,random_state=200+mode*10+j,early_stopping=False,
                     max_iter=18+j%3*3,tol=0,n_iter_no_change=50)
            model.fit(z,target)
            estimates.append(model.predict(t))
    return b.pred.values.astype(float)+scale(b)*np.mean(estimates,axis=0)
