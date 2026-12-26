import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from .stack import transform

def compact(z):
    z=transform(z)
    # Approximate pickup approach, accounting for a pause since the previous trip.
    z['pickupEffort']=z.ridfromdrop1*z.roadCost
    z['idleGap']=np.minimum(1,z.ridgap1/300)*z.roadCost
    z['exposure']=z.x_dist*z.pace
    z['shiftCost']=z.prep+z.ride/z.dayFactor
    z['timeTravel']=z.ride/z.timeFactor
    z['queueBusy']=z.restaurantcount15*z.prep
    z['gapCost']=z.ridgap1-z.ridprevlen1*z.roadCost
    z['approachNet']=z['pickupEffort']-np.maximum(z['gapCost']-18,0)
    z['delayBase']=z.restaurant+z.cuisine+z.partner
    z['pm']=z.x_minute.between(1140,1320).astype(int)
    z['am']=z.x_minute.between(720,840).astype(int)
    use="""pred prep pace dayFactor timeFactor length roadCost ride baseDelay detour x_vehicle x_age x_vr x_partner x_rr x_cuisine x_minute x_items x_day x_dow x_hour x_dist x_eu x_cross x_unitvalue x_value x_rlat x_rlon x_dlat x_dlon x_midlat x_midlon x_absdx x_absdy x_rush x_roffset x_doffset restaurant rider riderAdd profile week fleet motor orig dest end dayAdd timeAdd extra more busy cuisine delayBase venueMeal itemS queue idle venueQueue ridspread rwspread avspread restaurantspread tripspread ridraw rwraw avraw riderr rwerr averr triperr ridn rwn tripn custn ridgap1 ridfromdrop1 ridfromshop1 ridgap2 ridfromdrop2 ridprevlen1 ridprevdist1 ridprevitems1 ridapproach1 avfromdrop1 avgap1 x_prevrestaurant restaurantcount10 restaurantcount15 restaurantcount20 restaurantcount30 restaurantcount60 ridcount60 ridcount180 ridreturn ridslack ridslack2 ridrecent routeGain x_minOff riderVar closed effective direct timeAtPickup timeAtMidpoint pickupEffort idleGap exposure shiftCost timeTravel queueBusy gapCost approachNet pm am""".replace('itemS','items').split()
    return z[use]

def fit_compact(z,t,y):
    m=HistGradientBoostingRegressor(max_iter=490,max_leaf_nodes=55,learning_rate=.056,min_samples_leaf=37,l2_regularization=20,early_stopping=False,max_features=.72,random_state=123)
    m.fit(compact(z),y[z.index]-z.pred.to_numpy())
    return t.pred.to_numpy()+m.predict(compact(t))
