"""Compare V8 and V9 on matching held-out orders, using one fit per split."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import run
from day_check import by_date
import numpy as np
import pandas as pd

def summarize(seed,y,t,old,structural,combined,new):
    cross=t.x_cross.to_numpy()==1
    variable=t.ridspread.to_numpy()>=4.5
    records=[]
    for group,mask in [('All',np.ones(len(y),bool)),('Opposite sides',cross),('Same side',~cross),
                        ('Higher profile variability',variable),('Lower profile variability',~variable)]:
        e=new[mask]-y[mask]; b=old[mask]-y[mask]
        r=np.mean(e**2)**.5; r0=np.mean(b**2)**.5
        records.append(dict(seed=seed,group=group,orders=len(e),V8_RMSE=r0,V9_RMSE=r,
                 improvement_pct=100*(1-r/r0),V8_MAE=np.mean(abs(b)),V9_MAE=np.mean(abs(e)),
                 V9_bias=e.mean(),V9_p90=np.percentile(abs(e),90),V8_over10=(abs(b)>10).sum(),V9_over10=(abs(e)>10).sum()))
    models={'V8':old,'Structural contrasts':structural,'Forecast contrasts':combined,'V9':new}
    ablation=[]
    for label,p in models.items():
        e=p-y
        ablation.append(dict(seed=seed,model=label,RMSE=np.mean(e**2)**.5,MAE=np.mean(abs(e)),over10=(abs(e)>10).sum()))
    return records,ablation

def save(out,records,ablation):
    pd.DataFrame(records).to_csv(out/'validation.csv',index=False,float_format='%.6f')
    pd.DataFrame(ablation).to_csv(out/'ablation.csv',index=False,float_format='%.6f')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('dataset.zip'))
    parser.add_argument('--out',type=Path,default=Path('outputs'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        path=run.package_data(args.data,Path(tmp))
        f,y,_=run.load(path)
    records=[];ablation=[];daily=[]
    for seed in run.SEEDS:
        components=[]
        ix,t,p,_=run.estimate(f,y,seed,components=components)
        rows,stages=summarize(seed,y[ix],t,*components[-4:])
        assert np.isclose(run.rmse(p,y[ix]),rows[0]['V9_RMSE'])
        previous=components[-4]
        daily.append(by_date(seed,t.x_day,y[ix],previous,p))
        pd.DataFrame(daily).to_csv(args.out/'date_sensitivity.csv',index=False,float_format='%.6f')
        print(rows[0],flush=True)
        records.extend(rows);ablation.extend(stages)
        save(args.out,records,ablation)

if __name__=='__main__':main()
