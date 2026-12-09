"""Rank slope-break lines and test displacement direction on a common protected action bank."""

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .terrain_structure_lines import RULES, enhanced, predict_bank, serialize
from .terrain_structure_window import AXIS, E, MISMATCH, optical_choice, pull, trace
from .terrain_breakline_raster_solver import SETTINGS, SOLVER, region_data, solve_pair


LIMIT=224
ARMS=("base","terrain","legacy","aligned","reverse","matched","image_off","ranked","oracle_minus","oracle_plus")
SCALES=(8.,16.)
FLANKS=(-16.,-8.,0.,8.,16.)


def geometry_features(g,f,rows):
    at=np.array([r["position"] for r in rows])
    axes=np.array([r["normal"] for r in rows])
    t=axes[:,::-1]*[-1.,1.]
    center=(at[:,None]+t[:,None]*np.array([-12.,0.,12.])[None,:,None]/8.).reshape(-1,2)
    orient=np.repeat(axes,3,axis=0)
    models=[]
    quadratic=np.column_stack((np.ones(len(AXIS)),AXIS,AXIS**2))
    smooth_basis=np.linalg.qr(quadratic)[0]
    for z in (g,f):
        y=trace(z,center,orient)
        scan=E["profile_fit"](y)
        score=E["summarize_fits"](scan,"slope_break")
        shape=np.abs(score[2]).reshape(-1,3)
        gain=score[3].reshape(-1,3)
        offsets=score[1].reshape(-1,3)
        good=score[0].reshape(-1,3)
        # Compare a linear hinge to smooth curvature as a soft reliability feature.
        s0=y-y[:,:1]
        noise=np.mean((s0-(s0@smooth_basis)@smooth_basis.T)**2,axis=1)
        fraction=np.clip(1.-scan["level"]*(1.-gain.ravel())/np.maximum(noise,1.e-8),-2.,1.).reshape(-1,3)
        models.append((shape,gain,offsets,good,fraction))
    a,b=models
    return np.column_stack((np.log1p([q["power"]/.17 for q in rows]),
        np.array([q["path_m"] for q in rows]).clip(0,120)/120.,
        [q["bridge"] for q in rows],[q["agree"] for q in rows],
        *[x for m in models for x in (m[0][:,1], m[1][:,1], m[3].mean(1), m[4][:,1],
                                           np.abs(m[2]-m[2][:,1,None]).mean(1)/16.)],
        np.abs(a[2][:,1]-b[2][:,1])/16.,
        (np.minimum(a[0][:,1],b[0][:,1])/np.maximum(a[0][:,1],b[0][:,1]).clip(1.e-8, None))))


def reduce_rank(rows,features,budget):
    selected=[]
    for row in sorted(zip(rows,features,strict=True),key=lambda pair:(-float(pair[1]),*pair[0]["position"])):
        node=row[0]
        if any(np.linalg.norm(np.asarray(node["position"])-np.asarray(p["position"]))*8.<24. for p in selected):
            continue
        selected.append(node)
        if len(selected)>=budget:
            break
    return selected


def training_rank(x,y,blocks):
    x=np.asarray(x,float)
    y=np.asarray(y,float)
    size=np.asarray([np.sum(blocks==b) for b in blocks])
    w=(1./size)
    w/=w.sum()
    center=np.average(x,axis=0,weights=w)
    scale=np.sqrt(np.average((x-center)**2,axis=0,weights=w)).clip(.03,None)
    design=np.column_stack((np.ones(len(x)),(x-center)/scale))
    lam=np.r_[0.,np.repeat(.025,design.shape[1]-1)]
    def loss(beta):
        score=design@beta
        cost=np.sum(w*(np.logaddexp(0.,score)-y*score))+.5*np.sum(lam*beta**2)
        diff=design.T@(w*(expit(score)-y))+lam*beta
        return cost,diff
    fit=minimize(loss,np.zeros(design.shape[1]),jac=True,method="L-BFGS-B")
    assert fit.success
    return dict(center=center.tolist(),scale=scale.tolist(),beta=fit.x.tolist())


def ranks(model,x):
    return model["beta"][0]+((x-model["center"])/model["scale"])@np.asarray(model["beta"])[1:]


def rank_inputs(g,f,valid,tag,old):
    _,graphs=predict_bank(g,f,valid,(tag,))
    raw=enhanced(graphs[tag],RULES[tag])
    slopes=[r for r in raw if r["kind"]=="slope_break"]
    nodes=reduce_rank(slopes,[r["rank"] for r in slopes],LIMIT)
    # Preserve every previous nomination even where the enlarged pool's 24 m thinning rejects it.
    by_pos={tuple(r["position"]):r for r in nodes}
    for r in old:
        if r["kind"]=="slope_break":
            by_pos[tuple(r["position"])]=r
    rows=list(by_pos.values())
    features=geometry_features(g,f,rows) if rows else np.empty((0,16))
    return serialize(rows),features


def evidence(tensor,valid,row,centre,travel,shift=(0.,0.)):
    n=np.asarray(row["normal"])
    t=n[::-1]*[-1.,1.]
    x=np.array([-24.,-16.,-8.,-travel,0.,travel,8.,16.,24.])
    xy=(np.asarray(row["position"])+np.asarray(shift)+
        np.asarray(FLANKS)[:,None,None]*t[None,None]/8.+(x[None,:,None]+centre)*n[None,None]/8.)
    if not (pull(valid.astype(np.float32),xy)>.999).all() or np.any(xy<2.) or np.any(xy+2.>=np.asarray(valid.shape)):
        return None
    j=np.stack([pull(tensor[...,i],xy) for i in range(3)],axis=-1)
    n2=np.array([n[0]**2,n[1]**2,2.*n[0]*n[1]])
    t2=np.array([t[0]**2,t[1]**2,2.*t[0]*t[1]])
    energy=np.sqrt(np.maximum(j@n2,0.))
    spread=np.sqrt(np.maximum(j@t2,0.))
    context=np.median(np.hypot(energy[:,[0,1,7,8]],spread[:,[0,1,7,8]]))
    floor=max(float(context),1.e-9)
    high=np.log1p(energy/(spread+.75*floor))
    # Remove slow variation across either flank without sensitivity to brightness scale.
    side=.5*(np.median(high[:,:2],axis=1)+np.median(high[:,-2:],axis=1))
    responses=high[:,3:6]-side[:,None]
    med=np.median(responses,axis=0)
    a=responses[:,2]-responses[:,0]
    contrast=float(med[2]-med[0])
    direction=int(np.sign(contrast))
    coherence=float(np.mean(direction*a>.008))
    score=contrast*coherence
    return dict(score=score, coherence=coherence, context=float(context), strength=float(np.max(med)),
                orientation=float(np.median(energy[:,3:6]/np.maximum(energy[:,3:6]+spread[:,3:6],1.e-9))))


def robust_score(tensor,valid,row,knot,travel,origin=(0.,0.)):
    stable=[]
    for offset in ((0.,0.),(.25,0.),(-.25,0.),(0.,.25),(0.,-.25)):
        item=evidence(tensor,valid,row,knot,travel,np.asarray(origin)+offset)
        if item is None:
            return 0.
        stable.append(item["score"] if item["coherence"]>=.60 and item["orientation"]>=.53 else 0.)
    winner=int(np.sign(stable[0]))
    return float(winner*min(abs(v) for v in stable)) if winner and all(winner*v>0. for v in stable) else 0.


def matched_score(tensor,valid,row,knot,travel):
    current=evidence(tensor,valid,row,knot,travel)
    if current is None or current["context"]<=1.e-9:
        return None
    possible=[]
    for off in MISMATCH:
        e=evidence(tensor,valid,row,knot,travel,off)
        if e is not None and e["context"]>1.e-9 and .5<=e["context"]/current["context"]<=2.:
            delta=abs(np.log(e["context"]/current["context"]))+abs(e["orientation"]-current["orientation"])
            possible.append((delta,off))
    return min(possible)[1] if possible else None


def bank(g,f,v,tensor,catalog):
    choices=[]
    touched=np.zeros_like(v,bool)
    for row in sorted(catalog,key=lambda q:(-q["rank"],*q["position"])):
        if row["kind"]!="slope_break":
            continue
        local=region_data(g,f,v,row)
        if local is None or (row.get("path_m",0.)<30. and not row["agree"]):
            continue
        roi=local["roi"]
        supported=local["support"].reshape(local["shape"])
        if (touched[roi]&supported).any():
            continue
        pair=solve_pair(local)
        if pair is None:
            continue
        distance,opts,check=pair
        touched[roi]|=supported
        knot=local["fit"]["position_m"]
        peer=local["source"]
        offset=peer["position_m"]-knot
        legal=(peer["slope_change"]*local["fit"]["slope_change"]>0. and peer["gain"]>=.45 and abs(offset)<=12.)
        terrain=int(np.sign(offset)) if legal and abs(offset)>=.75*distance else 0
        e0=robust_score(tensor,v,row,knot,distance)
        shift=matched_score(tensor,v,row,knot,distance)
        row1=dict(**row,knot=knot,travel=distance,shape=local["shape"],terrain=terrain,
                  fab_offset_m=float(offset) if legal else 0.,photo=e0,
                  matched_photo=0. if shift is None else robust_score(tensor,v,row,knot,distance,shift),
                  has_matched=shift is not None,old=optical_choice(tensor,v,row,knot,distance))
        choices.append((row1,roi,{s:opts[s]["protected"] for s in (-1,1)}))
        if len(choices)>=SETTINGS["max_disjoint_actions"]:
            break
    return choices


def chosen(row,threshold,evidence_key="photo"):
    value=row[evidence_key]
    old=row["terrain"]
    # Keep the terrain choice when the optical evidence cannot survive registration jitter.
    if abs(value)<threshold:
        return old,False
    optical=int(np.sign(value))
    return optical, optical!=old


def output_maps(g,choices,ranked,threshold):
    out={k:g.astype(float).copy() for k in
         ("terrain","legacy","aligned","reverse","matched","image_off","ranked","oracle_minus","oracle_plus")}
    records=[]
    for choices0,names in ((choices,set(out)-{"ranked"}),(ranked,{"ranked"})):
        groups=defaultdict(list)
        for row,_,_ in choices0:
            groups[row["line_id"]].append(row)
        from .continuous_terrain_surface import oriented_majority
        old={}
        for group in groups.values():
            group.sort(key=lambda r:r["along_m"])
            old.update({tuple(r["position"]):s for r,s in zip(group,oriented_majority(group,"old"),strict=True)})
        for row,sl,options in choices0:
            aligned,took=chosen(row,threshold)
            reverse=-aligned if took else row["terrain"]
            other,_=chosen(row,threshold,"matched_photo")
            earlier=old[tuple(row["position"])]
            selections=dict(terrain=row["terrain"],legacy=row["terrain"] if earlier is None else earlier,
                            aligned=aligned,reverse=reverse,matched=other,image_off=row["terrain"],
                            ranked=aligned,oracle_minus=-1,oracle_plus=1)
            for k in names:
                s=selections[k]
                if s:
                    out[k][sl]+=options[s].reshape(row["shape"])
            records.append(dict(row=row,branch="ranked" if "ranked" in names else "common",selections=selections))
    return {"base":g,**{k:z.astype(np.float32) for k,z in out.items()}},records

