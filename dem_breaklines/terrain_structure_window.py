"""Automatically propose and write bounded valley and hillslope-break refinements."""
from collections import Counter
from functools import lru_cache
from . import profile_events

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .dali_effective_breakline import HingeSearch, POSITION_TOL_M
from .terrain_valley_profile import averaged_hinge, fixed_depth

E = vars(profile_events)
AXIS = profile_events.DISTANCE
LANES = np.array([-16.,-8.,0.,8.,16.])
KINDS = ("valley","slope_break")
MOVE = (2.,1.,.5)
MISMATCH = ((0.,8.),(0.,-8.),(8.,0.),(-8.,0.))
JITTER = ((.25,0.),(-.25,0.),(0.,.25),(0.,-.25))
RULE = dict(step_pixels=3, min_center_spacing_m=28., max_per_km2=64, max_edit_m=2.,
            optical_contrast=1.10, support_lanes_required=4, minimum_valley_depth=1.,
            valley_scale_m=48., tangent_support_m=18., source_match_m=12.)


def pull(z, xy):
    return map_coordinates(z, np.moveaxis(xy,-1,0), order=1, mode="nearest")


def trace(z,p,n,t=AXIS):
    return E["trace"](z,np.atleast_2d(p),np.atleast_2d(n),t)


def fit_bank(z, positions, normals, kind, strict=False, axis=AXIS):
    curves=trace(z,positions,normals,axis)
    return E["summarize_fits"](E["profile_fit"](curves),kind,strict)


def normals(z, pixels):
    a,b=np.gradient(gaussian_filter(z,.9,mode="nearest"))
    aa,ab=np.gradient(a)
    ba,bb=np.gradient(b)
    i,j=pixels.T
    cross=.5*(ab[i,j]+ba[i,j])
    hessian=np.stack((aa[i,j],cross,cross,bb[i,j]),axis=1).reshape(-1,2,2)
    eig,vec=np.linalg.eigh(hessian)
    return vec[np.arange(len(pixels)),:,np.argmax(abs(eig),axis=1)]


def proposal_bank(primary, g, f, valid):
    """Geometry-only fixed bank from three input terrain roles. Primary is an explicit anchor."""
    height,width=primary.shape
    # Include inner margins for every profile and its parallel lanes.
    r,c=np.meshgrid(np.arange(10,height-10,RULE["step_pixels"]),np.arange(10,width-10,RULE["step_pixels"]),indexing="ij")
    seeds=np.c_[r.ravel(),c.ravel()]
    out=[]
    sources={id(z):(name,z) for name,z in (("secondary",f),("anchor",primary),("terrain",g))}
    scanned=len(seeds)*len(sources)*len(KINDS)
    for name,source in sources.values():
        n=normals(source,seeds)
        t=np.c_[-n[:,1],n[:,0]]
        for kind in KINDS:
            good,step,sgn,gain=fit_bank(source,seeds,n,kind,True)
            rows=np.flatnonzero(good)
            if not len(rows):
                continue
            p=seeds[rows]+n[rows]*step[rows,None]/8.
            axis=n[rows]
            side=t[rows]
            local=fit_bank(primary,p,axis,kind)
            qualified=local[0] & (abs(local[1])<=12.) & (local[2]*sgn[rows]>0.)
            for offset in (-1.,1.):
                lane=fit_bank(primary,p+offset*side,axis,kind)
                qualified &= lane[0] & (abs(lane[1]-local[1])<=12.) & (lane[2]*local[2]>0.)
            lpos=p+axis*local[1][:,None]/8.
            band=lpos[:,None,None] + AXIS[None,None,:,None]*axis[:,None,None]/8. + LANES[None,:,None,None]*side[:,None,None]/8.
            mask=pull(valid.astype(float),band)>.999
            qualified &= mask.all((1,2))
            power=abs(local[2])*local[3]
            gfit,ffit=(fit_bank(z,lpos,axis,kind) for z in (g,f))
            g_ok=gfit[0]&(abs(gfit[1])<=RULE["source_match_m"])&(gfit[2]*local[2]>0.)
            f_ok=ffit[0]&(abs(ffit[1])<=RULE["source_match_m"])&(ffit[2]*local[2]>0.)
            for i in np.flatnonzero(qualified):
                score=float(power[i])
                out.append(dict(kind=kind, position=lpos[i], normal=axis[i], source_rank=int(g_ok[i])+int(f_ok[i]),
                                power=score, source=name,
                                coarse_g=float(gfit[1][i]) if g_ok[i] else None, coarse_f=float(ffit[1][i]) if f_ok[i] else None))
    priority=sorted(out,key=lambda z:(-z["power"],-z["source_rank"],z["kind"],*z["position"]))
    base=[]
    coords=[]
    target=max(1,int(np.ceil(RULE["max_per_km2"]*height*width*64./1.e6)))
    for item in priority:
        xy=item["position"]
        if coords and float(np.min(np.linalg.norm(np.asarray(coords)-xy,axis=1))*8.) < RULE["min_center_spacing_m"]:
            continue
        coords.append(xy)
        base.append(item)
        if len(base)>=target:
            break
    return base, dict(grid_trials=scanned, retained=len(base), before_spacing=len(priority))


def remove_chord(z):
    return z-np.interp(AXIS,AXIS[[0,-1]],z[[0,-1]])


def bound(z):
    shift=remove_chord(z)
    peak=float(np.max(abs(shift)))
    return shift*min(1.,RULE["max_edit_m"]/max(peak,1.e-9))


@lru_cache(maxsize=1)
def exact_search():
    return HingeSearch(AXIS,[-16.,16.])


def make_slope(base, change_sign):
    search=exact_search()
    solved=search.fit(base)
    strength=solved["slope_change"]
    knot=solved["position_m"]
    if strength*change_sign <= 0 or abs(knot)>9. or solved["gain"]<.45:
        return None
    templates={s:base+bound(strength*(averaged_hinge(AXIS-knot-4.*s,0.)-averaged_hinge(AXIS-knot,0.))) for s in (-1,1)}
    for move in MOVE:
        paired=[search.candidate_at(base,templates[k],knot+k*move) for k in (-1,1)]
        if any(p is None for p in paired):
            continue
        if any(p[1]["slope_change"]*strength<=0. or p[1]["gain"]<solved["gain"]-.1 or
               np.max(abs(p[0]-base))>RULE["max_edit_m"]+1.e-9 for p in paired):
            continue
        opts={-1:paired[0][0]-base,0:np.zeros_like(base),1:paired[1][0]-base}
        travel=[search.fit(base+opts[k])["position_m"]-knot for k in (-1,1)]
        np.testing.assert_allclose(travel,[-move,move],rtol=0.,atol=POSITION_TOL_M)
        return opts,knot,move,float(abs(strength)),None
    return None


def make_valley(sample,fit):
    ok,center,jump,_=fit
    if not ok[2] or sum(ok & (abs(center-center[2])<=8.))<RULE["support_lanes_required"]:
        return None
    aligned=ok & (abs(center-center[2])<=8.)
    if not (aligned[:2].any() and aligned[3:].any()):
        return None
    knot=float(center[2])
    depth=fixed_depth(AXIS,sample[2],knot)
    scale=float(np.clip((depth-RULE["minimum_valley_depth"])/1.,0.,1.))
    if scale<.05:
        return None
    a=min(float(jump[2]),float(np.median(jump[aligned])))
    length=RULE["valley_scale_m"]
    opts={}
    sol=2.
    for key in (-1,0,1):
        x=AXIS-knot-sol*key
        opts[key]=scale*bound(a*(averaged_hinge(x,0.)-averaged_hinge(x,length)))
    max_peak=min(np.max(abs(arm)) for arm in opts.values())
    opts={key:z*(max_peak/max(np.max(abs(z)),1.e-8)) for key,z in opts.items()}
    if max_peak<.01:
        return None
    return opts,knot,sol,a,depth


def optical_tensor(rgb,valid=None):
    gray=rgb.mean(axis=-1) if rgb.ndim==3 else rgb
    dy,dx=np.gradient(gray,8.)
    result=np.stack((dy*dy,dx*dx,dy*dx),axis=-1)
    if valid is not None:
        result=np.where(valid[...,None],result,0.)
    return result


def texture_energy(tensor,p,n,kind,knot,movement,placement):
    tangent=np.array([-n[1],n[0]])
    along=np.array([-8.,0.,8.])
    side=np.array([0.]) if kind=="slope_break" else np.array([-12.,12.])
    coords=np.asarray(placement)+p+along[None,:,None]*tangent/8.+(knot+movement+side[:,None,None])*n/8.
    values=np.stack([pull(tensor[...,j],coords) for j in range(3)],axis=-1)
    amplitude=np.sqrt(np.maximum(values @ [n[0]**2,n[1]**2,2.*n[0]*n[1]],0.))
    return float(np.min(np.median(amplitude,axis=1)))


def optical_choice(tensor,valid,row,knot,move,placement=(0.,0.), describe=False):
    p,n,kind=(row[k] for k in ("position","normal","kind"))
    centre=p+np.asarray(placement)
    tangent=np.array([-n[1],n[0]])
    support=pull(valid.astype(float),centre+np.array([-18.,0.,18.])[:,None,None]*n/8.
                 +np.array([-8.,0.,8.])[None,:,None]*tangent/8.)
    if np.any(support<.999) or np.any(centre<4.) or np.any(centre+4.>=np.asarray(valid.shape)):
        return None
    scores={k:texture_energy(tensor,p,n,kind,knot,move*k,placement) for k in (-1,0,1)}
    top=max(scores,key=scores.get)
    ordered=sorted(scores.values())
    choice = int(top) if ordered[-1]>1.e-8 and ordered[-1]>=RULE["optical_contrast"]*max(ordered[-2],1.e-8) else None
    return (choice,float(np.mean(ordered))) if describe else choice


def apply_patch(result, norm, p, axis, values):
    m=int(np.ceil((40.+RULE["tangent_support_m"])/8.))+1
    i,j=np.floor(p).astype(int)
    ib,ie=max(0,i-m),min(result.shape[0],i+m+1)
    jb,je=max(0,j-m),min(result.shape[1],j+m+1)
    rr,cc=np.indices((ie-ib,je-jb))
    dr,dc=(rr+ib-p[0])*8.,(cc+jb-p[1])*8.
    x=dr*axis[0]+dc*axis[1]
    y=-dr*axis[1]+dc*axis[0]
    w=np.where(abs(y)<RULE["tangent_support_m"],.5*(1.+np.cos(np.pi*y/RULE["tangent_support_m"])),0.)
    signal=np.interp(x,AXIS,values,left=0.,right=0.)
    sl=np.s_[ib:ie,jb:je]
    result[sl]+=w*signal
    norm[sl]+=w*(abs(x)<40.)


def infer(anchor,glo,fab,tensors,valid,guard="balanced"):
    """Run independent seed selection and score variants on one common action bank."""
    catalog, counts=proposal_bank(anchor,glo,fab,valid)
    empty=("base","terrain","fixed_sharp","aligned","reverse","shift0","shift1","shift2","shift3","matched","stable")
    arms=(*empty,*[key for key in tensors if key!="aligned"])
    accum={k:(np.zeros_like(anchor,dtype=np.float32),np.zeros_like(anchor,dtype=np.float32)) for k in arms if k!="base"}
    outcomes=[]
    status=Counter()
    for row in catalog:
        p,n,kind=(row[k] for k in ("position","normal","kind"))
        if guard=="strict" and row["source_rank"]<1:
            status[f"{kind}_source_veto"]+=1
            continue
        if kind=="slope_break" and row["source_rank"]<1:
            status["slope_break_source_veto"]+=1
            continue
        t=np.array([-n[1],n[0]])
        lanes=p+LANES[:,None]*t/8.
        profiles=trace(anchor,lanes,np.broadcast_to(n,(len(lanes),2)))
        fitted=E["summarize_fits"](E["profile_fit"](profiles),kind)
        made=(make_valley(profiles,fitted) if kind=="valley" else make_slope(profiles[2],fitted[2][2]))
        if made is None:
            status[f"{kind}_no_legal_curve"]+=1
            continue
        opts,knot,movement,amplitude,depth=made
        peers=[row[k] for k in ("coarse_g","coarse_f") if row[k] is not None]
        target=float(np.mean(peers)-knot) if peers else 0.
        nominal=int(np.sign(target)) if abs(target)>=.75*movement and peers else 0
        terrain=nominal if kind=="slope_break" else (0 if peers else None)
        constant=0 if kind=="valley" else terrain
        selections={"terrain":terrain,"fixed_sharp":constant}
        votes={name:optical_choice(a,valid,row,knot,movement) for name,a in tensors.items()}
        choice=votes["aligned"]
        stable=choice if choice is not None and all(
            optical_choice(tensors["aligned"],valid,row,knot,movement,d)==choice for d in JITTER
        ) else None
        used=constant if choice is None else choice
        here=optical_choice(tensors["aligned"],valid,row,knot,movement,describe=True)
        offsets=[optical_choice(tensors["aligned"],valid,row,knot,movement,d,True) for d in MISMATCH]
        supported=[(i,item) for i,item in enumerate(offsets) if item is not None]
        matched=min(supported,key=lambda pair:abs(np.log1p(pair[1][1]/1.e-8)-np.log1p(here[1]/1.e-8))) if here is not None and supported else None
        matched=matched if matched is not None and min(here[1],matched[1][1])>1.e-8 and .5<=matched[1][1]/here[1]<=2. else None
        selections.update(aligned=used,reverse=constant if choice is None else -choice,
                          matched=constant if matched is None or matched[1][0] is None else matched[1][0],
                          stable=constant if stable is None else stable)
        selections.update({f"shift{i}":constant if item is None or item[0] is None else item[0]
                           for i,item in enumerate(offsets)})
        selections.update({a:constant if v is None else v for a,v in votes.items() if a!="aligned"})
        max_change=float(np.max(abs(opts[used]))) if used is not None else 0.
        for name,key in selections.items():
            if key is not None and np.any(np.abs(opts[key])>1.e-7):
                apply_patch(*accum[name],p,n,opts[key])
        status[f"{kind}_legal"]+=1
        status[f"{kind}_optical_selected"]+=choice is not None and choice!=constant
        outcomes.append(dict(kind=kind,position=p.tolist(),normal=n.tolist(),anchor_position_m=knot,travel_m=movement,
                             coarse_support=row["source_rank"],proposal_source=row["source"],selections=selections,
                             votes=votes,matched_shift_index=None if matched is None else matched[0],
                             jitter_preserves_choice=choice is not None and stable is not None,signed_strength=amplitude,photo_change_m=max_change,baseline_depth_m=depth,
                             curves={str(k):v.tolist() for k,v in opts.items()}))
    heights=dict(base=anchor)
    for name,(numerator,degree) in accum.items():
        adjustment=np.where(valid,numerator/np.maximum(1.,degree),0.)
        assert float(np.max(abs(adjustment)))<=RULE["max_edit_m"]+1.e-6
        heights[name]=anchor+adjustment
    roster=[dict(kind=r["kind"],position=r["position"].tolist(),normal=r["normal"].tolist(),
                 power=r["power"],source_rank=r["source_rank"],source=r["source"]) for r in catalog]
    return heights,dict(**counts,selection_counts=status,proposals=roster,events=outcomes)

