"""Smooth corrections with separate uncertainty estimates for long and erratic trips."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning
import warnings

def inputs(v,h):
    a=v.join(h)
    use="""pace dayFactor timeFactor roadCost baseDelay ride prep x_vehicle x_age x_vr x_partner
        x_items x_dist x_eu x_cross restaurant rider riderAdd profile week motor dest timeAdd dayAdd
        busy venueMeal queue idle venueQueue ridspread rwspread avspread restaurantspread
        riderr salience sleep pick early before load30 isCross phase phaseAdd
        ridfromdrop1 ridfromshop1 ridprevlen1 ridapproach1 restaurantcount15 restaurantcount30 ridcount60
        profilePace profileShift ratingShift ratingPace wetRider wetPace wetPickup prior_returnKm
        prior_restaurantSize15 prior_ridSize180 previous mealSize extraItems volume""".split()
    z=a[use].copy()
    m=a.x_minute
    duration=(a.x_eu+.40*a.x_cross)*a.baseDelay
    service=a.prep-a.riderAdd-a.dest-a.pick-a.vehicleAdd-a.idle-a.dayAdd
    shift=a.profilePace+a.ratingPace+a.phase+sum(a['pace_'+k] for k in ['twilight','harmony','twice','doublecos'])
    pace=a.pace-shift-a.wetPace-a.week
    z['duration']=duration
    z['service']=service
    z['base']=a.restaurant+a.cuisine+a.partner
    z['normal']=pace
    z['shift']=np.cos(m*np.pi/720)
    z['work']=np.sin(m*np.pi/720)
    z['since']=np.log1p(a.ridgap1)
    z['last']=np.log1p(a.x_prevrestaurant)
    z['weekend']=(a.x_dow>=5).astype(float)
    z['overlap']=np.clip(a.ridgap1-a.ridprevlen1*a.roadCost-20,-40,40)
    z['approach']=np.minimum(50,a.roadCost*a.ridfromdrop1)
    z['load']=z.approach-service
    z['partial']=a.x_eu*a.roadCost
    z['weight']=np.log1p(a.ridn)
    z['wcount']=np.log1p(a.rwn)
    z['destcount']=np.log1p(a.custn)
    z['venuecount']=np.log1p(a.restaurantn)
    z['meal']=m.between(720,839.999).astype(float)+2*m.between(1140,1319.999).astype(float)
    z['free']=a.prior_gapETA.clip(-35,60)
    z['back']=a.prior_returnTime.clip(0,65)
    z['wait']=a.prior_wait.clip(-35,40)
    z['available']=a.prior_gapFood.clip(-20,70)
    z['exposure']=a.ridspread*a.roadCost
    z['first']=a.prior_ridLag.gt(420).astype(float)
    z['approachTime']=z['back']-service
    z['netload']=np.maximum(0,z.approachTime+np.maximum(-z.free,0))
    z['deviation']=a.ridspread-a.avspread
    z['shiftTravel']=duration*shift
    z['paceTravel']=duration*pace
    z['weekTravel']=duration*a.week
    z['slowTravel']=duration*a.wetPace
    z['traffic']=z.paceTravel*(a.timeFactor-1)
    z['crossTime']=a.x_cross*a.roadCost
    z['rare']=np.clip((a.ridspread-4.2)/1.65,0,1)
    z['rareDuration']=z.rare*duration
    z['rareService']=z.rare*(service-20)
    z['risk']=a.ridspread*duration
    z['surge']=a.venueMeal+a.queue+a.busy+a.venueQueue
    def rush(minute):
        return .34*np.exp(-.5*((minute-575)/53)**2)+.24*np.exp(-.5*((minute-805)/43)**2)+.35*np.exp(-.5*((minute-1115)/63)**2)
    z['start']=rush(m)
    z['mid']=rush(m+service+a.ride*.5)
    z['change']=(z.mid-z.start)*z.paceTravel
    z['later']=(rush(m+service+a.ride)-z.mid)*z.paceTravel
    scale=(3.05+.089*z.partial+.038*service+.44*duration*(a.ridspread-3.8).clip(0,4)).clip(3,25)
    return z.fillna(0.).to_numpy(np.float32),scale.to_numpy()

def smooth(a,b,h,y):
    X,scale=inputs(a,h)
    V,other=inputs(b,h)
    norm=StandardScaler()
    X=np.clip(norm.fit_transform(X),-5,5)
    V=np.clip(norm.transform(V),-5,5)
    target=np.clip((y[a.index]-a.pred.values)/scale,-4.5,4.5).astype('float32')
    estimates=[]
    with warnings.catch_warnings(),threadpool_limits(limits=1):
        warnings.simplefilter('ignore',ConvergenceWarning)
        for j in range(5):
            model=MLPRegressor(hidden_layer_sizes=(96,48),activation='relu',solver='adam',batch_size=512,
                learning_rate_init=.0023,alpha=.28,random_state=831+j,early_stopping=False,
                max_iter=22+j%3*4,tol=0,n_iter_no_change=50)
            model.fit(X,target)
            estimates.append(model.predict(V))
    return b.pred.values.astype(float)+other*np.mean(estimates,axis=0)
