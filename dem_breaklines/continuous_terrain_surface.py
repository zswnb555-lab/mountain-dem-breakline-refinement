"""Write line-supported terrain profiles into a shared locally constrained elevation surface."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from .terrain_structure_window import (AXIS, E, JITTER, LANES, MISMATCH, apply_patch,
                                      fit_bank, make_slope, make_valley, optical_choice, trace)


SURFACE_SETTINGS={
    "grade_008":.08,
    "grade_014":.14,
    "grade_022":.22,
}
STEP_CAP=2.
CROSS=np.array([[0,1,0],[1,1,1],[0,1,0]],bool)


def bound_grade(delta,valid,edge_limit):
    """Midpoint of the bounded lower and upper grading envelopes on the 8 m grid."""
    lo=delta.astype(np.float64)
    hi=lo.copy()
    iterations=int(np.ceil(np.ptp(delta)/edge_limit))+1
    for _ in range(iterations):
        lo=np.minimum(lo,minimum_filter(lo,footprint=CROSS,mode="nearest")+edge_limit)
        hi=np.maximum(hi,maximum_filter(hi,footprint=CROSS,mode="nearest")-edge_limit)
    graded=(lo+hi)*.5
    # Enforce zero at invalid cells, keeping the magnitude bounded by distance to them.
    if not valid.all():
        limit=np.where(valid,STEP_CAP,0.)
        for _ in range(int(np.ceil(STEP_CAP/edge_limit))+1):
            limit=np.minimum(limit,minimum_filter(limit,footprint=CROSS,mode="nearest")+edge_limit)
        graded=np.clip(graded,-limit,limit)
    assert np.max(abs(np.diff(graded,axis=0)))<=edge_limit+1.e-8
    assert np.max(abs(np.diff(graded,axis=1)))<=edge_limit+1.e-8
    return graded.astype(np.float32)


def candidate_actions(g,f,valid,tensor,catalog):
    for row in catalog:
        p=np.asarray(row["position"])
        axis=np.asarray(row["normal"])
        kind=row["kind"]
        knots,off,jump,_=fit_bank(g,p,axis,kind)
        if not knots[0] or abs(off[0])>12. or jump[0]*row["jump"]<=0.:
            continue
        p=p+axis*off[0]/8.
        companion=np.asarray([-axis[1],axis[0]])
        lanes=p+LANES[:,None]*companion/8.
        sample=trace(g,lanes,np.broadcast_to(axis,(len(lanes),2)))
        fit=E["summarize_fits"](E["profile_fit"](sample),kind)
        made=make_valley(sample,fit) if kind=="valley" else make_slope(sample[2],jump[0])
        if made is None:
            continue
        options,knot,travel,_,depth=made
        base=dict(position=p,normal=axis,kind=kind)
        peer,pivot,pj,_=fit_bank(f,p,axis,kind)
        proposed=float(pivot[0]-knot)
        terrain=int(np.sign(proposed)) if kind=="slope_break" and peer[0] and pj[0]*jump[0]>0 and abs(proposed)>=.75*travel else 0
        vote=optical_choice(tensor,valid,base,knot,travel)
        jitter=vote is not None and all(optical_choice(tensor,valid,base,knot,travel,d)==vote for d in JITTER)
        on=optical_choice(tensor,valid,base,knot,travel,describe=True)
        offsets=[optical_choice(tensor,valid,base,knot,travel,d,True) for d in MISMATCH]
        compatible=[(i,b) for i,b in enumerate(offsets) if on is not None and b is not None and
                    min(on[1],b[1])>1.e-8 and .5<=b[1]/on[1]<=2.]
        matched=min(compatible,key=lambda x:abs(np.log(x[1][1]/on[1]))) if compatible else None
        yield dict(**row, centre=p, terrain=terrain, aligned_vote=vote, jitter=jitter,
                   matched_vote=None if matched is None else matched[1][0], matched_here=matched is not None,
                   travel=travel, options=options, depth=depth)


def oriented_majority(path,key):
    if len(path)<2:
        return [None]*len(path)
    sign=np.ones(len(path),int)
    for i in range(1,len(path)):
        sign[i]=sign[i-1]*(1 if np.dot(path[i-1]["normal"],path[i]["normal"])>=0. else -1)
    votes=np.array([99 if r[key] is None else r[key]*sgn for r,sgn in zip(path,sign,strict=True)])
    decisions=[]
    for i,row in enumerate(path):
        k=np.array([abs(r["along_m"]-row["along_m"])<=48. for r in path])
        qualified=votes[k & (votes!=99)]
        if len(qualified)<2:
            decisions.append(None)
            continue
        count=np.bincount(qualified+1,minlength=3)
        win=1 if count[1]==count.max() else int(count.argmax())
        decisions.append(int((win-1)*sign[i]) if count[win]>=max(2.,.6*len(qualified)) else None)
    return decisions


def write_surface(g,f,valid,tensor,catalog):
    groups=defaultdict(list)
    for action in candidate_actions(g,f,valid,tensor,catalog):
        groups[action["line_id"]].append(action)
    variants=("geom","line","reverse","matched","valley","slope")
    maps={k:(np.zeros_like(g,dtype=np.float32),np.zeros_like(g,dtype=np.float32)) for k in variants}
    counts=defaultdict(int)
    for group in groups.values():
        path=sorted(group,key=lambda q:q["along_m"])
        observed=oriented_majority(path,"aligned_vote")
        negative=oriented_majority(path,"matched_vote")
        for row,choice,displace in zip(path,observed,negative,strict=True):
            if row["path_m"]<32. and not row["agree"]:
                continue
            fallback=row["terrain"]
            selected=fallback if choice is None else choice
            other=fallback if displace is None else displace
            reversal=fallback if choice is None else -choice
            values=dict(geom=fallback,line=selected,reverse=reversal,matched=other,
                        **{"valley" if row["kind"]=="valley" else "slope":selected})
            counts["legal_"+row["kind"]]+=1
            counts["optical_different"]+=int(selected!=fallback)
            counts["matched_different"]+=int(row["matched_here"] and other!=selected)
            for name,key in values.items():
                update=row["options"][key]
                if np.max(abs(update))<1.e-7:
                    continue
                apply_patch(*maps[name],row["centre"],np.asarray(row["normal"]),update)
    changes={name:np.where(valid,total/np.maximum(1.,weight),0.) for name,(total,weight) in maps.items()}
    for name,value in SURFACE_SETTINGS.items():
        changes[name]=bound_grade(changes["line"],valid,value)
        changes[name+"_geom"]=bound_grade(changes["geom"],valid,value)
        changes[name+"_reverse"]=bound_grade(changes["reverse"],valid,value)
        changes[name+"_matched"]=bound_grade(changes["matched"],valid,value)
    heights={"glo":g,**{name:g+delta for name,delta in changes.items()}}
    return heights,dict(counts)


def difference_metric(z,ref,valid):
    stats=[]
    for a,b in ((0,2),(2,0),(1,2),(2,1),(-1,2),(-2,1)):
        r=slice(max(a,0),z.shape[0]+min(a,0))
        s=slice(max(-a,0),z.shape[0]+min(-a,0))
        valid_diff=(valid[r,b:] & valid[s,:-b]) if b else (valid[r,:] & valid[s,:])
        shift=b or z.shape[1]
        target=z[r,shift:] - z[s,:-shift] if b else z[r,:]-z[s,:]
        actual=ref[r,shift:] - ref[s,:-shift] if b else ref[r,:]-ref[s,:]
        if valid_diff.any():
            stats.append(np.mean(abs(target[valid_diff]-actual[valid_diff])))
    return float(np.mean(stats))

