"""Estimate how a pickup delay moves a trip into or out of a busy period."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .temporal import predictors

def compact(frame,h):
    x=predictors(frame,h)
    cols="""prep ride pace dayFactor timeFactor length x_eu x_cross roadCost x_vehicle x_vr x_age x_partner x_minute
    x_items x_day x_dow x_hour x_dist x_rlat x_rlon x_dlat x_dlon restaurant rider riderAdd profile week
    dest dayAdd timeAdd busy cuisine venueMeal idle venueQueue ridspread rwspread avspread restaurantspread
    ridraw riderr ridn rwn custn ridgap1 ridfromdrop1 ridfromshop1 ridprevlen1 ridapproach1 avfromdrop1
    avgap1 x_prevrestaurant restaurantcount10 restaurantcount15 restaurantcount20 restaurantcount30
    restaurantcount60 ridcount60 routeGain x_minOff salience sleep pick early isCross phase phaseAdd varPace
    normalPace duration exposure baseRide nuisance shiftCost2 service norm travel impact
    slowDay wetPace wetPickup wetVehicle profilePace profileShift ratingPace ratingShift vehicleDate
    previous pickupShift mealSize busyMeal shortWait prior_ridSize180 prior_restaurantSize15
    prior_restaurantSize30 prior_partnerN60 prior_gapETA prior_gapFood prior_priorETA prior_returnKm
    prior_returnTime prior_backtrack prior_queueOverlap prior_wait prior_mealDemand prior_workload""".split()
    z=x[cols].copy()
    z['typicalPace']=x.normalPace-x.wetPace-x.profilePace-x.ratingPace-x.week
    z['typicalCost']=z.typicalPace*x.baseDelay
    z['relative']=x.roadCost/(z.typicalCost.clip(lower=1.5))
    z['busyExposure']=x.travel*x.timeFactor
    z['exceed']=x.roadCost*(x.x_eu-x.x_dist)
    z['priorSlack']=x.prior_ridLag-x.prior_priorETA
    z['overlap']=np.maximum(0,-z.priorSlack)
    z['pickupSlack']=z.priorSlack+x.service
    z['queueWork']=x.prior_restaurantSize15+x.restaurantcount15*4
    z['approachCost']=x.prior_returnTime-x.service+z.overlap
    z['typicalTime']=z.typicalCost*(x.x_eu+.4*x.x_cross)
    z['shiftSpeed']=x.travel-z.typicalTime
    z['uncertainty']=x.ridspread*x.duration
    z['localTime']=x.x_minute+x.service
    def rush(m):
        return .34*np.exp(-.5*((m-575)/53)**2)+.24*np.exp(-.5*((m-805)/43)**2)+.35*np.exp(-.5*((m-1115)/63)**2)
    z['trafficStart']=rush(x.x_minute)
    z['trafficAfter']=rush(z.localTime)
    z['change']=(z.trafficAfter-z.trafficStart)*x.travel
    z['trafficEnd']=rush(z.localTime+x.travel)
    z['transition']=(rush(z.localTime+.5*x.travel)-z.trafficStart)*x.travel
    z['noisy']=np.clip((x.ridspread-4.3)/1.4,0,1)
    z['reliability']=np.minimum(3,x.ridspread/3)
    z['scaled']=3.2+.12*x.travel+.05*x.service+.8*x.duration*z.noisy
    return z

def estimate(a,b,h,y):
    z,t=compact(a,h),compact(b,h)
    reg=HistGradientBoostingRegressor(learning_rate=.064,max_iter=360,max_leaf_nodes=35,min_samples_leaf=48,
       l2_regularization=21.,max_features=.77,early_stopping=False,random_state=15)
    reg.fit(z,(y[a.index]-a.pred.values)/z.scaled.values)
    return b.pred.values+t.scaled.values*reg.predict(t)
