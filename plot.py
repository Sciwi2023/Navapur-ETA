"""Draw a static summary with measured data from two reproducible comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
folder=Path(__file__).parent/'evidence'
scores=pd.read_csv(folder/'validation.csv')
bands=pd.read_csv(folder/'distance_bands.csv').query("seed == 42")
a=scores.query("group == 'All'").reset_index(drop=True)
route=pd.read_csv(folder/'route_test.csv').query("group == 'All'")
navy='#12334A';teal='#006D67';muted='#486477';gray='#93ADBC';accent='#A34410'
fig=plt.figure(figsize=(14,8),facecolor='white')
def txt(x,y,label,size=11,color=navy,weight='normal',ha='left'):
    fig.text(x,y,label,color=color,fontsize=size,weight=weight,ha=ha)
def line(x1,x2,y1,y2,color='#D8E3E6',width=1.0):
    fig.add_artist(Line2D([x1,x2],[y1,y2],transform=fig.transFigure,color=color,lw=width,solid_capstyle='butt'))
txt(.052,.931,'NAVAPUR ETA    /    AI CONFLUENCE 2026    /    IIT GUWAHATI',11,teal,'bold')
txt(.052,.852,'Why can a short delivery take longer?',26,navy,'bold')
txt(.052,.799,'For orders 1–2 km apart, delivery averaged 30 minutes on the same side of the estimated boundary and 48 across it.',13,muted)
line(.052,.947,.757,.757)
txt(.052,.689,'Delivery time by straight-line distance',15,navy,'bold')
txt(.052,.645,'Mean observed minutes on held-out orders for seed 42',11,muted)
ax=fig.add_axes([.09,.293,.374,.295])
for flag,color,marker in [('Same side',teal,'o'),('Opposite sides',accent,'s')]:
    b=bands[bands.group==flag]
    pos=np.arange(len(b))
    ax.plot(pos,b.actual_mean,color=color,lw=2.4,marker=marker,markersize=7,label=flag)
    for i,v in enumerate(b.actual_mean):
        ax.text(i,v+(3.4 if flag=='Opposite sides' else -5.7),f'{v:.0f}',color=color,fontsize=11,ha='center',weight='bold')
ax.set_xticks(pos,[f'{lo}–{hi}' for lo,hi in zip(b.lower_km,b.upper_km)])
ax.set_ylim(15,79)
ax.set_yticks([20,40,60])
ax.tick_params(labelsize=10,colors=muted,length=0,pad=9)
ax.set_axisbelow(True);ax.grid(axis='y',color='#E2ECEF',lw=.8)
ax.spines[:].set_visible(False)
ax.set_xlabel('Straight-line distance (km)',color=muted,fontsize=11,labelpad=10)
ax.legend(bbox_to_anchor=(.49,1.08),loc='center',frameon=False,ncol=2,fontsize=10,labelcolor=navy)
line(.5,.5,.208,.706)
txt(.536,.689,'Submission model comparison',15,navy,'bold')
txt(.536,.645,'RMSE in minutes across matching 80/20 splits',11,muted)
for x,label in [(.572,'Seed'),(.68,'V8'),(.78,'V9'),(.895,'Reduction')]:
    txt(x,.577,label,11,muted,'bold','center')
line(.536,.947,.556,.556)
for i,r in a.iterrows():
    y=.522-i*.033
    txt(.572,y,str(int(r.seed)),11,navy,'normal','center')
    txt(.68,y,f'{r.V8_RMSE:.3f}',12,muted,'normal','center')
    txt(.78,y,f'{r.V9_RMSE:.3f}',12,teal,'bold','center')
    txt(.895,y,f'{r.improvement_pct:.2f}%',11,navy,'normal','center')
line(.536,.947,.299,.299)
for x,s in [(.572,'Mean'),(.68,f'{a.V8_RMSE.mean():.3f}'),(.78,f'{a.V9_RMSE.mean():.3f}'),(.895,f'{100*(1-a.V9_RMSE.mean()/a.V8_RMSE.mean()):.2f}%')]:
    txt(x,.257,s,12,teal,'bold','center')
txt(.536,.207,'Lower RMSE is better. Each split holds out 15,477 orders.',10.4,muted)
line(.052,.947,.175,.175)
txt(.052,.124,f'In a separate tree model, adding the boundary and estimated route length reduced mean RMSE from {route.direct_RMSE.mean():.2f} to {route.route_RMSE.mean():.2f} minutes.',12,navy,'bold')
txt(.052,.076,'The seven splits overlap. Seeds 42 and 786 guided model selection. Seed 6872 provided an additional check of the fixed model.',10.5,muted)
txt(.052,.038,'These are local results. The inferred boundary describes patterns in fictional data. It does not establish a physical barrier.',10.5,muted)
fig.savefig(folder/'Validation.png',dpi=155)
