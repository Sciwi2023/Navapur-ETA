import numpy as np
def geo(x,curve):
 for s in ['r','d']:
  x[s+'offset']=(x[s+'lon'].astype(float)-75.04)*1000-np.interp((x[s+'lat'].astype(float)-16.39)*1000,np.arange(0,261,5),curve)
 x['cross']=(x.roffset*x.doffset<0).astype(int)
 for k in ['man','eu']:
  costs=[]
  for lat,lon in [(16.4445,75.0472),(16.5256,75.0526),(16.5992,75.038)]:
   def leg(s):
    a=(x[s+'lat']-lat)*111;b=(x[s+'lon']-lon)*106.7
    return np.hypot(a,b) if k=='eu' else abs(a)+abs(b)
   costs.append(leg('r')+leg('d'))
  x[k]=np.where(x.cross,np.min(costs,axis=0),x.dist if k=='eu' else x.manhattan)
 return x
