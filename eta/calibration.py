"""Profile-aware adjustment to the residual ensemble.

The same correction strength is not optimal for all orders. Parameters were
chosen using development splits 42 and 786. This step uses predictions and
training-fold statistics exclusively.
"""
import numpy as np

def stages(b,ensemble,local):
    spread=b.ridspread.to_numpy(dtype=float)
    # Apply a smaller correction to volatile profiles. Avoid an abrupt cutoff.
    risk=np.clip((spread-3.1)/2.25,0.,1.)
    confidence=1.-risk
    # Compare the tree/neural average to the long-fit structural estimate.
    # Winsorize large differences so an unusual order cannot dominate.
    gap=np.clip(ensemble-b.pred.to_numpy(),-10.,10.)
    strength=.40*confidence-.065*risk
    scaled=ensemble+local+strength*gap
    # Partially pool two sparsely estimated effects and retain the
    # local clock correction more strongly for consistent profiles.
    shift=np.clip(b.ratingShift.to_numpy(),-1.,1.)
    crossing=np.clip(b.wetCross.to_numpy(),-1.,1.)
    final=scaled+confidence*(.12*local-.58*shift)-(.35+1.05*risk)*crossing
    return np.maximum(0.,scaled),np.maximum(0.,final)

def refine(a,b,x,h,y,predictions,adjustment):
    ensemble=np.average(predictions,axis=0,weights=[.13,.105,.13,.09,.125,.17,.25])
    return stages(b,ensemble,adjustment)[1]
