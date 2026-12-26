"""Refine estimates for time of day and travel costs from a shorter list of spatial effects."""
from .adaptive import blocks
import numpy as np
import pandas as pd
def design(x,mode):
    x=x.copy()
    x['length']=x.eu+0.37*x.cross-.13
    x['uptown']=x['midlat']>16.53
    x['dinner']=((x.minute>=1140)&(x.minute<1320)).astype(float)
    x['lunch']=((x.minute>=720)&(x.minute<840)).astype(float)
    x['late']=(x.minute>=1080).astype(float)
    x['earlyhrs']=(x.minute<660).astype(float)
    x['lagfactor']=np.maximum(0,1-x.prevrid/150)
    x['relocate']=x.approach*x.lagfactor
    x['unit']=0
    x['window']=x.minute//10
    groups=blocks(x,2)
    A,B,C,D,E=groups
    cache={}
    def term(key,name,scale,coef=1.):
        if key not in cache:
            names=key.split()
            cache[key]=pd.factorize(x[key] if len(names)==1 else pd.MultiIndex.from_frame(x[names]))[0]
        return name,cache[key],scale*np.broadcast_to(coef,len(x)).astype('float64')
    A.extend([term('rid','riderLunch',.76,x.lunch),term('rid','riderPm',.76,x.dinner),
              term('av','startShift',1.22,x.earlyhrs),term('av','endShift',1.26,x.late),
              term('partner vehicle','relocation',.22,x.relocate),
              term('cuisine','mealCost',.75,x.peakmeal*(x['items']-2)),
              term('seg','shiftCross',.8,x.cross)])
    A[:]=[(nm,k,v*{'salience':.44,'dest':2.7,'venueMeal':1.2,'riderAdd':1.1,'busy':.62,
                  'vehicleAdd':1.15,'dayAdd':2.,'isCross':.72,'extra':.22,'more':1.2}.get(nm,1.)) for nm,k,v in A]
    B.extend([term('av','firstHalf',.18,x.earlyhrs),term('av','lastHalf',.18,x.late)])
    D.extend([term('window','rushMinute',.029)])
    E[:]=[(nm,k,v*{'orig':.31,'end':.39,'link':.35,'cell1':.43,'cell2':.5,'local':.14,
                 'metric':.26,'scale':.23}.get(nm,1.) ) for nm,k,v in E]
    return x,groups
