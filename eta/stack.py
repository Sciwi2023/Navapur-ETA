import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

def transform(Z):
    z=Z.copy()
    # Grouped rider attributes are proxies only. All lagged trips start strictly earlier.
    for group in ['rid','av']:
        gap=z[group+'gap1']; km=z[group+'fromdrop1']
        z[group+'return']=np.minimum(12,km)*z.pace*z.baseDelay
        z[group+'slack']=gap-z[group+'prevlen1']*z.roadCost-16
        z[group+'slack2']=z[group+'slack']-z[group+'return']
        z[group+'recent']=km*np.exp(-gap/120)
        z[group+'idleFlag']=gap>210
    z['routeGain']=z.x_eu-z.x_dist
    z['x_minOff']=np.minimum(abs(z.x_roffset),abs(z.x_doffset))
    z['riderVar']=z.ridspread*z.ride
    z['errRatio']=z.ridspread/(z.pace+.01)
    z['closed']=z.x_prevrestaurant.clip(upper=20)
    z['dayRush']=z.dayFactor*z.x_rush
    z['portion']=z.x_items*z.x_unitvalue
    z['rushCost']=z.ride*z.x_rush
    z['effective']=z.x_eu*z.roadCost
    z['direct']=z.x_dist*z.roadCost+z.prep
    z['timeAtPickup']=z.x_minute+z.prep
    z['timeAtMidpoint']=z.x_minute+z.prep+z.ride*.5
    return z.drop(columns=['x_ridfreq','x_tripfreq','x_dropfreq'])
def predict(z,t,y,config):
    z=transform(z);t=transform(t)
    if config==1:
        pars=dict(max_leaf_nodes=31,learning_rate=.054,max_iter=350,min_samples_leaf=52,l2_regularization=25,max_features=.76,random_state=13)
    elif config==2:
        pars=dict(max_leaf_nodes=63,learning_rate=.05,max_iter=420,min_samples_leaf=27,l2_regularization=14,max_features=.80,random_state=65)
    else:
        pars=dict(max_leaf_nodes=19,learning_rate=.07,max_iter=300,min_samples_leaf=75,l2_regularization=45,max_features=.85,random_state=786)
    model=HistGradientBoostingRegressor(early_stopping=False,**pars)
    model.fit(z,y[z.index]-z.pred.to_numpy())
    return t.pred.to_numpy()+model.predict(t)
