"""Reproduce this competition entry from a fresh official dataset ZIP."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import argparse, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from eta.clean import load
from eta.calibrate import calibrate
from eta.refined import prepare,structure,crossfit
from eta.history import history
from eta.adaptive import features,blocks,derived,residual
from eta.effects import design
from eta.third import third
from eta.model import rmse
from eta.temporal import fit_tables, train
from eta.dispatch import estimate as dispatch
from eta.network import mlp
from eta.smooth import smooth
from eta.neighbors import correction

SEEDS=(42,786,2026,19,9157,3141,6872)

def package_data(source,folder):
    if source.is_dir():return source
    with ZipFile(source) as z:
        for name in ('train.csv','test.csv','sample_submission.csv'):
            (folder/name).write_bytes(z.read(name))
    return folder

def estimate(f,y,seed,old=False,components=None,v6=False,v7=False,v8=False):
    if seed==0:
        tr=np.arange(len(y));va=np.arange(len(y),len(f))
    else:
        tr,va=train_test_split(np.arange(len(y)),test_size=.20,random_state=seed)
    print('Fitting geography using',len(tr),'labeled orders.',flush=True)
    curve=calibrate(f,tr,y)
    x=prepare(f,curve)
    h=history(x)
    x=features(x,h)
    predictions=[]
    if old:
        for mode in (1,2):
            print('Fitting V5 base model',mode,flush=True)
            base,terms=(x,blocks(x,1)) if mode==1 else design(x,2)
            a,b=crossfit(base,terms,tr,va,y,seed=255 if mode==1 else 93)
            predictions.append(residual(derived(a,h),derived(b,h),y,mode))
        predictions.append(third(x,h,tr,va,y))
        return va,b,np.maximum(0,np.average(predictions,axis=0,weights=[.25,.25,.5])),curve

    print('1. Fitting the meal-time model',flush=True)
    base,terms=design(x,2)
    a,b=crossfit(base,terms,tr,va,y,seed=93)
    predictions.append(residual(derived(a,h),derived(b,h),y,2))
    print('2. Fitting the day and shift model',flush=True)
    a,b=fit_tables(x,tr,va,y,1)
    predictions.append(train(a,b,h,y,1))
    first=b
    print('3. Fitting the earlier-order model',flush=True)
    a,b=fit_tables(x,tr,va,y,2)
    predictions.append(train(a,b,h,y,2))
    second=b
    print('4. Estimating delays around pickup',flush=True)
    predictions.append(dispatch(a,b,h,y))
    print('5. Fitting neural corrections',flush=True)
    predictions.append(mlp(a,b,h,y,3))
    if v6:
        return va,b,np.maximum(0,np.average(predictions,axis=0,weights=V6_WEIGHTS)),curve
    print('6. Learning a second estimate of trip uncertainty',flush=True)
    a,b=fit_tables(x,tr,va,y,3)
    predictions.append(train(a,b,h,y,3))
    print('7. Estimating smooth corrections by duration and pickup load',flush=True)
    predictions.append(smooth(a,b,h,y))
    if components is not None:
        components.extend(predictions)
    print('8. Calibrating with similar training orders',flush=True)
    adjustment=correction(a,b,x,y)
    if components is not None:
        components.append(adjustment)
    result=np.maximum(0,np.average(predictions,axis=0,weights=WEIGHTS)+adjustment)
    if v7:
        return va,b,result,curve
    print('9. Refining predictions for local travel patterns',flush=True)
    from eta.calibration import refine
    final=refine(a,b,x,h,y,predictions,adjustment)
    if v8:
        return va,b,final,curve
    print('10. Comparing structural and residual forecasts',flush=True)
    from eta.finalize import final_prediction
    structural,combined=final_prediction(final,first,second,b,predictions)
    from eta.region import adjust
    best=adjust(x,tr,va,y,b,combined)
    if components is not None:
        components.extend([final,structural,combined,best])
    return va,b,best,curve

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('dataset.zip'))
    parser.add_argument('--out',type=Path,default=Path('outputs'))
    parser.add_argument('--validate',action='store_true',help='Run all seven validation splits before final training')
    parser.add_argument('--v5',action='store_true',help='Reproduce the previous V5 entry')
    parser.add_argument('--v6',action='store_true',help='Reproduce the previous V6 entry')
    parser.add_argument('--v7',action='store_true',help='Reproduce V7')
    parser.add_argument('--v8',action='store_true',help='Reproduce V8')
    args=parser.parse_args()
    if sum([args.v5,args.v6,args.v7,args.v8])>1:
        parser.error('Choose one version per run')
    version='V5' if args.v5 else 'V6' if args.v6 else 'V7' if args.v7 else 'V8' if args.v8 else 'V9'
    args.out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as tmp:
        path=package_data(args.data,Path(tmp));f,y,ids=load(path)
        template=pd.read_csv(path/'sample_submission.csv')
    assert len(y)==77382 and len(ids)==33061 and ids.is_unique
    assert len(set(ids))==len(template) and set(ids)==set(template.id)
    if args.validate:
        records=[]
        for seed in SEEDS:
            va,t,pred,curve=estimate(f,y,seed,args.v5,v6=args.v6,v7=args.v7,v8=args.v8)
            row=dict(seed=seed,n=len(va),RMSE=rmse(y[va],pred),MAE=np.abs(y[va]-pred).mean())
            print(row,flush=True);records.append(row)
        pd.DataFrame(records).to_csv(args.out/f'scores_{version}.csv',index=False)
    _,t,pred,curve=estimate(f,y,0,args.v5,v6=args.v6,v7=args.v7,v8=args.v8)
    df=pd.DataFrame({'id':ids,'delivery_minutes':pred}).set_index('id').loc[template.id].reset_index()
    target=args.out/f'Navapur_{version}.csv'
    df.to_csv(target,index=False,float_format='%.6f')
    s=pd.read_csv(target)
    assert s.columns.tolist()==template.columns.tolist()==['id','delivery_minutes']
    assert s.id.equals(template.id) and s.id.is_unique and np.isfinite(s.delivery_minutes).all()
    assert (s.delivery_minutes>=0).all() and target.stat().st_size<5_000_000
    print(target,'verified',len(s),'predictions. SHA256',hashlib.sha256(target.read_bytes()).hexdigest())

V6_WEIGHTS=[.15,.15,.22,.16,.32]
WEIGHTS=[.13,.105,.13,.09,.125,.17,.25]
if __name__=='__main__':main()
