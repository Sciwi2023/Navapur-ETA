"""Regularized combination of the structural estimates and the seven forecasts."""
import numpy as np

def final_prediction(previous, first, second, third, forecasts):
    # The structural predictions use the same labels but successively change
    # the amount of smoothing, prior activity features and precision weights.
    risk=np.clip((third.ridspread.to_numpy(dtype=float)-3.1)/2.25,0.,1.)
    safe=1.-risk
    gap32=np.clip(third.pred.to_numpy()-second.pred.to_numpy(),-3.,3.)
    gap21=np.clip(second.pred.to_numpy()-first.pred.to_numpy(),-3.,3.)
    movement=(.29*safe+.035*risk)*gap32+(.13*safe+.19*risk)*gap21
    structural=np.maximum(0.,previous+movement)
    # Consistent profiles lean toward the regularized tree. Variable profiles
    # lean toward the first neural ensemble. Each contrast keeps total mass fixed.
    food,day,activity,pickup,neural,regular,smooth=forecasts
    tree=.055*(regular-neural)+.042*(regular-smooth)
    adaptive=.06*(neural-food)+.03*(neural-day)
    delta=safe*tree+risk*adaptive
    result=np.maximum(0.,structural+np.clip(delta,-1.,1.))
    return structural,result
