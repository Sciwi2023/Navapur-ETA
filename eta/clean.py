"""Build travel and order-level attributes using only the official order fields."""
import pandas as pd, numpy as np
from sklearn.cluster import DBSCAN
def load(data):
    train=pd.read_csv(data/'train.csv'); test=pd.read_csv(data/'test.csv')
    a=pd.concat([train.drop(columns='delivery_minutes'),test],ignore_index=True)
    s=a.order_time
    p=np.where(s.str.contains('T'),2,np.where(s.str[2]=='-',1,0))
    t=pd.to_datetime(s.where(p!=1),format='mixed',utc=True).fillna(pd.to_datetime(s.where(p==1),format='%d-%m-%Y %H:%M',utc=True))
    t=t+pd.to_timedelta((p==2)*330,unit='m')
    assert t.notna().all()
    day=(t.dt.normalize()-t.dt.normalize().min()).dt.days.to_numpy()
    h=t.dt.hour.to_numpy(); mins=h*60+t.dt.minute.to_numpy()+t.dt.second.to_numpy()/60
    dow=t.dt.dayofweek.to_numpy()
    rlat=a.restaurant_lat.to_numpy(); rlon=a.restaurant_lon.to_numpy(); dlat=a.drop_lat.to_numpy(); dlon=a.drop_lon.to_numpy()
    dx=(dlon-rlon)*111.195*np.cos(np.deg2rad((dlat+rlat)/2)); dy=(dlat-rlat)*111.195; dist=np.hypot(dx,dy)
    rest=np.full(len(a),-1); offset=0
    for _,g in a.groupby('cuisine'):
        coords,inv=np.unique(g[['restaurant_lat','restaurant_lon']].to_numpy(),axis=0,return_inverse=True)
        lab=DBSCAN(eps=.0003,min_samples=1,n_jobs=3).fit_predict(coords)[inv]
        rest[g.index]=lab+offset;offset+=lab.max()+1
    veh=a.rider_vehicle.map({'Bike':'motorcycle','MOTORCYCLE':'motorcycle','Scooty':'scooter','SCOOTER':'scooter','Cycle':'bicycle','BICYCLE':'bicycle','EV':'electric_scooter','E-SCOOTER':'electric_scooter'}).fillna(a.rider_vehicle)
    pay=a.payment_method.str.lower().replace({'cash_on_delivery':'cash','cod':'cash'})
    rider=a.rider_age.fillna(-1).astype(str)+'_'+a.rider_rating.astype(str)+'_'+veh
    midx=(rlon+dlon)/2;midy=(rlat+dlat)/2
    f=pd.DataFrame(dict(partner=p,day=day,hour=h,dow=dow,minute=mins,dist=dist,dx=dx,dy=dy,absdx=abs(dx),absdy=abs(dy),manhattan=abs(dx)+abs(dy),rlat=rlat,rlon=rlon,dlat=dlat,dlon=dlon,midlat=midy,midlon=midx,items=a.items_count,value=a.order_value,unitvalue=a.order_value/a.items_count,age=a.rider_age.fillna(-1),rr=a.restaurant_rating,vr=a.rider_rating))
    for k,col in [('restaurant',rest),('cuisine',a.cuisine),('payment',pay),('vehicle',veh),('rider',rider)]:
        f[k]=pd.factorize(col)[0]
    f['route_angle']=np.arctan2(dy,dx)
    for k,lat,lon in [('rest',rlat,rlon),('drop',dlat,dlon),('mid',midy,midx)]:
        f['dist_center_'+k]=np.hypot((lat-np.median(rlat))*111,(lon-np.median(rlon))*106.7)
    f=f.astype('float32')
    f['cust']=DBSCAN(eps=.0002,min_samples=1).fit_predict(a[['drop_lat','drop_lon']])
    f['rid']=pd.factorize(pd.MultiIndex.from_frame(f[['partner','rider']]))[0]
    return f,train.delivery_minutes.to_numpy(),test.id
