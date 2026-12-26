"""Time-dependent profile effects and earlier pickup activity."""
from .refined import structure, crossfit
from .extra import compact
from sklearn.ensemble import HistGradientBoostingRegressor
import pandas as pd
import numpy as np

def features(x,h):
    x=x.copy()
    m=x['minute']
    x['twilight']=np.sin((m-960)*2*np.pi/1440)
    x['harmony']=np.cos((m-960)*2*np.pi/1440)
    x['twice']=np.sin(m*4*np.pi/1440)
    x['doublecos']=np.cos(m*4*np.pi/1440)
    x['halfmeal']=((m>=1140)&(m<1320)).astype(float)-((m>=720)&(m<840)).astype(float)
    x['approach']=h.ridfromdrop1.fillna(5.).clip(upper=11)-3
    x['sleep']=((h.ridgap1.fillna(600)>540)).astype(float)
    x['first']=((h.ridgap1.fillna(600)>120)).astype(float)
    x['before']=np.exp(-x.prevrestaurant/20)
    x['quarters']=((m+30)//120)
    x['after']=x.minute//180
    x['load30']=h.restaurantcount30
    x['load60']=h.restaurantcount60
    x['road']=x.eu-x.dist
    return x

def blocks(x,mode):
    config={'extra':.33,'busy':.52,'more':.6,'dest':.57,'riderAdd':1.95,'vehicleAdd':1.5,
            'venueMeal':1.5,'hourDay':.28,'orig':.45,'end':.3,'link':.35,
            'local':.55,'cell1':.36,'cell2':.28,'week':.32,'venueQueue':.32,
            'dayAdd':.5,'queue':.6,'idle':.3,'rider':1.2,'dow':.52}
    if mode==2:
        config.update(week=.23,link=.17,cell1=.13,cell2=.12,orig=.28,end=.24,dest=.48,more=.3,extra=.2,venueQueue=.22,busy=.4)
    terms=[[(nm,g,v*config.get(nm,1)) for nm,g,v in group] for group in structure(x)]
    prep,speed,day,time,route=terms
    ids={}
    def term(name,key,sd,mod=1.):
        if key not in ids:
            a=key.split()
            ids[key]=pd.factorize(x[key] if len(a)==1 else pd.MultiIndex.from_frame(x[a]))[0]
        v=x[mod].to_numpy(float) if isinstance(mod,str) else np.broadcast_to(mod,len(x))
        return name,ids[key],sd*v
    prep.extend([term('salience','restaurant',1.25,'halfmeal'),term('sleep','av',1.9,'sleep'),
                 term('pick','partner vehicle',.42,'approach'),term('early','partner',1.65,'first'),
                 term('before','partner',1.4,'before'),term('load30','partner',.86,'load30'),
                 term('load60','partner',.6,'load60'),term('isCross','vehicle',1.85,'cross')])
    route.extend([term('metric','partner',.27,'cross'),term('scale','vehicle',.055,'road')])
    for nm in ['twilight','harmony','twice','doublecos']:
        speed.append(term('pace_'+nm,'av',.176 if mode==1 else .24,nm))
        prep.append(term('level_'+nm,'av',.65,nm))
    if mode==1:
        speed.append(term('phase','av quarters',.14))
        prep.append(term('phaseAdd','av quarters',.52))
    else:
        speed.append(term('phase','av after',.13))
        prep.append(term('phaseAdd','rid after',.45))
    return terms

def derived(t,h):
    v=t.join(h)
    z=compact(v).copy()
    for col in ['salience','sleep','pick','early','before','load30','load60','isCross','metric','scale','phase','phaseAdd']:
        z[col]=v[col]
    z['varPace']=sum(v['pace_'+k] for k in ['twilight','harmony','twice','doublecos'])
    z['varPrep']=sum(v['level_'+k] for k in ['twilight','harmony','twice','doublecos'])
    z['normalPace']=z.pace-z.varPace-z.phase
    z['baseRide']=z.normalPace*z.length*z.baseDelay
    z['timeDelta']=z.ride-z.baseRide
    z['basic']=z.prep-z.pick-z.early-z.varPrep-z.sleep-z.phaseAdd
    z['excess']=z.ridspread-z.avspread
    z['duration']=z.x_eu*z.baseDelay
    z['risk']=z.ridspread*z.duration
    z['scaleRoad']=z.x_eu*z.roadCost
    z['speedWeight']=z.ridspread/(1+z.pace)
    z['rushDiff']=z.ride*(z.timeFactor-1)
    z['arrive']=z.x_minute+z.basic
    z['gapDelay']=z.ridgap1-z.ridprevlen1*z.roadCost-z.basic
    z['interaction']=z.x_cross*z.pace*z.baseDelay
    z['lag']=z.ridfromdrop1*z.pace
    z['idle120']=(z.ridgap1>120).astype(float)
    z['lagBusy']=np.where(z.ridgap1<120,z.ridfromdrop1,0)
    z['night']=(z.ridgap1>=550).astype(float)
    return z

def residual(z,t,y,mode):
    p=HistGradientBoostingRegressor(learning_rate=.048,max_iter=410 if mode==1 else 500,
        max_leaf_nodes=46 if mode==1 else 54,min_samples_leaf=32,l2_regularization=19,
        max_features=.72,random_state=2030+mode,early_stopping=False)
    p.fit(z,y[z.index]-z.pred.to_numpy())
    return t.pred.to_numpy()+p.predict(t)
