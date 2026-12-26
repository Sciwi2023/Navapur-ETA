from .model import *
from .bends import geo

def prepare(x,curve):
    x=geo(setup(x),curve)
    x['length']=1.065*x.eu+.22*x.cross
    x['side']=x.cross*100+np.round((x.midlat-16.4)*100)
    x['path']=x.cross*1000+x.vehicle
    x['half']=x.minute//15
    x['period']=x.minute//60
    x['recent']=0.
    for key in ['restaurant','rid']:
        prior=np.zeros(len(x));prev=np.zeros(len(x))
        for ix in x.groupby(key,sort=False).indices.values():
            t=x.clock.values[ix];s=np.sort(t)
            start=s.searchsorted(t)
            prior[ix]=start-s.searchsorted(t-35)
            prev[ix]=np.where(start==0,300,np.minimum(t-s[start-1],300))
        x['prior'+key]=prior
        x['prev'+key]=prev
    x['queue']=np.zeros(len(x))
    for ix in x.groupby('restaurant',sort=False).indices.values():
        t=x.clock.values[ix];s=np.sort(t)
        x.loc[ix,'queue']=s.searchsorted(t)-s.searchsorted(t-15)
    x['idle']=np.clip((x.prevrid-100)/200,0,1)
    x['peakmeal']=(((x.minute>=720)&(x.minute<840))|((x.minute>=1140)&(x.minute<1320))).astype(float)
    return x
def structure(x):
    def val(k):return x[k].to_numpy(float)
    d=val('length'); it=val('items')-2.3; rush=val('rush')
    groups={}
    def part(n,key,sd,mult=1):
        if key not in groups:
            fields=key.split()
            groups[key]=pd.factorize(x[fields[0]] if len(fields)==1 else pd.MultiIndex.from_frame(x[fields]))[0]
        return n,groups[key],np.broadcast_to(sd*mult,len(x)).copy()
    prep=[part('partner','partner',5),part('cuisine','cuisine',5),part('items','cuisine',1.3,it),
          part('payment','payment',1),part('dayAdd','day',1.5),part('timeAdd','seg',1),
          part('restaurant','restaurant',8),part('extra','restaurant partner',1.5),
          part('busy','restaurant',3,rush),part('more','restaurant',.35,it),
          part('dest','cust',2.1),part('riderAdd','rid',1.5),part('vehicleAdd','vehicle',1),
          part('queue','partner',3,val('queue')),part('venueQueue','restaurant',1.4,val('queue')),
          part('idle','partner',3,val('idle')),part('venueMeal','restaurant',2.6,val('peakmeal'))]
    route=[part('local','side',.5),part('orig','restaurant',.30),part('end','cust',.30),
           part('cell1','rcell0 dcell0',.28),part('cell2','rcell1 dcell1',.28),
           part('link','trip',.34)]
    speed=[part('motor','vehicle',1.5),part('fleet','partner vehicle',.55),part('profile','av',1.1),part('rider','rid',.9),part('week','rw',.38)]
    day=[part('weather','day',.20)]
    time=[part('hour','half',.18),part('dow','dow',.05),part('hourDay','day hour',.036)]
    return [prep,speed,day,time,route]

def latent(x,terms,idx,q,y,iterations=19,precision=None):
    """Alternate five regularized least squares updates, each conditional on remaining blocks."""
    d=x.length.values.astype(float)
    init=[np.full(len(x),20.),np.full(len(x),4.0),np.ones(len(x)),np.ones(len(x)),d+.15]
    fields=[s[idx].copy() for s in init]
    work=[[[key[idx],v[idx],np.zeros(key.max()+1)] for nm,key,v in group] for group in terms]
    Y=y[idx].astype(float)
    for j in range(iterations):
        for ell,group in enumerate(work):
            a,b,c,h,l=fields
            coef=[1.,c*h*l,b*h*l,b*c*l,b*c*h][ell]
            err=Y-a-b*c*h*l
            weight=np.clip(6/(2+b*c*h*l*.16),.28,1.7) if j>=3 else 1.
            if j>=4:weight=weight*np.minimum(1.,14/(np.abs(err)+1e-4))
            if precision is not None and j>=2:
                weight=weight*precision
            for k,v,beta in group:
                w=coef*v
                err+=w*beta[k]
                fields[ell]-=v*beta[k]
                beta[:]=np.bincount(k,weights=w*weight*err,minlength=len(beta))/(np.bincount(k,weights=weight*w*w,minlength=len(beta))+18)
                fields[ell]+=v*beta[k];err-=w*beta[k]
    a,b,c,h,l=fields
    r=Y-a-b*c*h*l
    o={};parts=[]
    for group,base,cache in zip(terms,init,work):
        field=base[q].copy()
        for (nm,k,v),(_,_,beta) in zip(group,cache):
            o[nm]=v[q]*beta[k[q]];field+=o[nm]
        parts.append(field)
    a,b,c,h,l=parts
    o.update(prep=a,pace=b,dayFactor=c,timeFactor=h,length=l,ride=b*c*h*l,roadCost=b*c*h,baseTrip=b*l,baseDelay=c*h,detour=l-d[q],pred=a+b*c*h*l)
    return o,r
def table(x,terms,idx,q,y,precision=None,iterations=19):
    o,r=latent(x,terms,idx,q,y,precision=precision,iterations=iterations)
    for k in ['partner','day','dow','minute','ridfreq','hour','dist','manhattan','dx','dy','rlat','rlon','dlat','dlon','midlat','midlon','age','vehicle','vr','rr','cuisine','items','value','unitvalue','priorrestaurant','prevrestaurant','priorrid','prevrid','tripfreq','dropfreq','rush','cross','roffset','doffset','eu','man','length','dist_center_rest','dist_center_drop','dist_center_mid','absdx','absdy']:
        o['x_'+k]=x[k].values[q]
    for key in ['rid','rw','restaurant','cust','trip','day','av']:
        k=x[key].values.astype(int);ig=k[idx]; qg=k[q];dim=k.max()+1
        n=np.bincount(ig,minlength=dim)[qg]
        for nm,v in [('err',r),('spread',abs(r)),('raw',y[idx]-40)]:
            o[key+nm]=np.bincount(ig,weights=v,minlength=dim)[qg]/(n+3)
        o[key+'n']=n
    o['scaledExtra']=o['roadCost']*(x.eu.values[q]-x.dist.values[q])
    o['baseKm']=o['roadCost']*x.dist.values[q]
    o['travelFraction']=o['ride']/np.maximum(5,o['pred'])
    return pd.DataFrame(o,index=q).astype('float32')
def crossfit(x,terms,train,q,y,seed=42,folds=5):
    splits=KFold(folds,shuffle=True,random_state=seed)
    frames=[table(x,terms,train[i],train[j],y) for i,j in splits.split(train)]
    return pd.concat(frames).loc[train],table(x,terms,train,q,y)
