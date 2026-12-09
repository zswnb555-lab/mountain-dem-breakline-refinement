"""Independent-reference event scores and conventional optical filtering."""
import numpy as np
from scipy.ndimage import uniform_filter

from .terrain_breakline_raster_solver import SOLVER
from .terrain_structure_window import AXIS, E, trace

RADIUS, EPS = 3, .01

def slope(z,p,n,targets):
    return trace(z,p,n,np.asarray(targets))


def costs(grid,rows,truth):
    chosen=[r for r in rows if r["kind"]!="valley"]
    if not chosen:
        return []
    xy=np.asarray([e["position"] for e in chosen])
    n=np.asarray([e["direction"] for e in chosen])
    exact=trace(grid,xy,n)
    a=E["event_scores"](grid,chosen)
    scores=[]
    for i,(e,value) in enumerate(zip(chosen,a,strict=True)):
        if e["kind"]=="optical_edge":
            scores.append(dict(id=e["event"],negative=True,metrics={"false_positive":value["false_positive"]}))
            continue
        ref=np.asarray(e["reference_profile"])
        ref_fit=SOLVER.fit(ref)
        station=ref_fit["position_m"] if abs(ref_fit["position_m"]-e["reference_center_m"])<=4. else e["reference_center_m"]
        fit=SOLVER.fit(exact[i])
        ok=bool(value["detected"] and fit["slope_change"]*e["reference_sign"]>0. and fit["gain"]>=.35)
        metric=dict(position_m=float(abs(fit["position_m"]-station)) if ok else 32.,
                    position_discrete_m=value["location_penalty_m"],angle_deg=value["slope_angle_change_mae_deg"])
        for label,span in (("left20_m",[-36.,-16.]),("right20_m",[16.,36.]),
                           ("through20_m",[-10.,10.]),("outer72_m",[-36.,36.])):
            # Equal reference knots and common 80 m intensity-free profile support for all arms.
            at=np.asarray(span)+np.clip(station,-4.,4.)
            a0=np.interp(at,AXIS,ref)
            observed=slope(grid,xy[i],n[i],at)[0]
            metric[label]=float(abs((observed[1]-observed[0])-(a0[1]-a0[0])))
        scores.append(dict(id=e["event"],negative=False,metrics=metric))
    return scores


def guided_filter(z, rgb, valid):
    """Apply gray-guided local linear filtering to the bilinear DEM."""
    i = np.asarray(rgb,dtype=float) @ [0.299,0.587,0.114]
    z = np.asarray(z,dtype=float)
    size = 2 * RADIUS + 1
    n = np.maximum(uniform_filter(valid.astype(float),size=size,mode="constant"),1.e-10)
    def mean(x):
        return uniform_filter(np.where(valid,x,0.),size=size,mode="constant")/n
    mi, mz = mean(i), mean(z)
    a = (mean(i*z)-mi*mz)/(np.maximum(mean(i*i)-mi*mi,0.)+EPS)
    b = mz - a*mi
    return np.where(valid,mean(a)*i + mean(b),z).astype(np.float32)


