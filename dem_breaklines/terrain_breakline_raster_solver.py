"""Realize slope-break displacement in raster space with exact flank constraints."""

from collections import Counter, defaultdict

import numpy as np

from .continuous_terrain_surface import oriented_majority
from .dali_effective_breakline import HingeSearch
from .terrain_structure_window import AXIS, MISMATCH, optical_choice


PITCH=8.
LANES=np.array([-12.,0.,12.])
TARGETS=(2.,1.,.5)
SIDES=np.array([[-36.,-16.],[16.,36.],[-36.,36.]])
SETTINGS=dict(requested_displacements_m=TARGETS, lanes_m=LANES.tolist(), two_side_spans_m=SIDES.tolist(),
              max_peak_m=1.2, max_new_flank_difference_m=.002, fit_tolerance_m=.15, min_fit_gain=.53,
              support_normal_m=44.,support_tangent_m=26., max_disjoint_actions=40)
SOLVER=HingeSearch(AXIS,(-16.,16.))
ARMS=("base","standard","project_location","protected","terrain","reverse","matched")


def bilinear(box,position):
    """Sample pixel-centred coordinates using the same linear operator as the deployed raster."""
    h,w=box
    u=position.reshape(-1,2)
    i,j=np.floor(u).astype(int).T
    if np.any(i<0) or np.any(j<0) or np.any(i+1>=h) or np.any(j+1>=w):
        return None
    r,c=(u-np.floor(u)).T
    m=np.zeros((len(u),h*w))
    k=np.arange(len(u))
    for a,b,weights in ((0,0,(1.-r)*(1.-c)),(1,0,r*(1.-c)),(0,1,(1.-r)*c),(1,1,r*c)):
        m[k,(i+a)*w+j+b]=weights
    return m


def row_operator(target):
    h=SOLVER.residualize(np.maximum(AXIS-target,0.))
    d=SOLVER.residualize(-(AXIS>target).astype(float))
    s=d*(h@h)-h*(h@d)
    return s/max(np.linalg.norm(s),1.e-9)


def normalize_rows(matrix):
    return matrix/np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1.e-10)


def project(template,weight,station, rhs, fixed):
    a=normalize_rows(np.r_[station[None],fixed])
    constraint=np.r_[rhs/max(np.linalg.norm(station),1.e-10),np.zeros(len(fixed))]
    aw=a*weight
    lagrange=np.linalg.lstsq(aw@a.T,constraint-a@template,rcond=1.e-9)[0]
    result=template+aw.T@lagrange
    if np.max(abs(a@result-constraint))>.0001:
        return None
    return result


def region_data(g,f,v,r):
    p=np.asarray(r["position"],float)
    n=np.asarray(r["normal"],float)
    tangent=n[::-1]*[-1.,1.]
    span=int(np.ceil(np.hypot(44.,26.)/PITCH))+1
    i,j=np.floor(p).astype(int)
    if i-span<0 or j-span<0 or i+span+1>g.shape[0] or j+span+1>g.shape[1]:
        return None
    roi=np.s_[i-span:i+span+1,j-span:j+span+1]
    z=g[roi].astype(np.float64)
    f0=f[roi].astype(np.float64)
    relative=p-[i-span,j-span]
    q=(relative+LANES[:,None,None]*tangent[None,None]/PITCH+
       AXIS[None,:,None]*n[None,None]/PITCH)
    a=bilinear(z.shape,q)
    if a is None or not (a@v[roi].ravel().astype(float)>.999).all():
        return None
    a=a.reshape(len(LANES),len(AXIS),-1)
    y=a@z.ravel()
    base=SOLVER.fit(y[1])
    if base["gain"]<SETTINGS["min_fit_gain"] or abs(base["position_m"])>10. or base["slope_change"]*r["jump"]<=0.:
        return None
    fits=[SOLVER.fit(row) for row in y]
    two=sum(r["slope_change"]*base["slope_change"]>0. and abs(r["position_m"]-base["position_m"])<=12.
            and r["gain"]>=.35 for r in fits)
    if two<2:
        return None
    g0=z.ravel()
    source=SOLVER.fit(a[1]@f0.ravel())
    xy=(np.moveaxis(np.indices(z.shape),0,-1)-relative)*PITCH
    s=xy@n
    t=xy@tangent
    w1=np.where(abs(s)<44.,.5+.5*np.cos(np.pi*s/44.),0.)
    w2=np.where(abs(t)<26.,.5+.5*np.cos(np.pi*t/26.),0.)
    weight=(w1*w2*v[roi]).ravel()
    flank=[]
    for lane in a:
        for left,right in SIDES:
            fl=np.interp(left,AXIS,np.arange(len(AXIS)))
            fr=np.interp(right,AXIS,np.arange(len(AXIS)))
            assert fl.is_integer() and fr.is_integer()
            flank.append(lane[int(fr)]-lane[int(fl)])
    conservation=weight>1.e-12
    return dict(roi=roi,g=g0,fit=base,source=source,side_fits=fits,operator=a,base_curves=y,
                protect=np.vstack((flank,conservation)), mean_row=conservation[None],s=s.ravel(),w=weight,shape=z.shape,
                support=(a>1.e-10).any(axis=(0,1))|conservation)


def form_edits(local,move):
    g0,b,a,base,s,w=(local[k] for k in ("g","fit","operator","base_curves","s","w"))
    target=b["position_m"]+move
    nom=b["position_m"]
    hinge=np.maximum(s-target,0.)-np.maximum(s-nom,0.)
    # Subtract the along-normal end-to-end trend from the translation template.
    edge=np.array([-40.,40.])
    ends=np.maximum(edge-target,0.)-np.maximum(edge-nom,0.)
    template=(hinge-np.interp(s,edge,ends))*b["slope_change"]*w
    operator=row_operator(target)
    row=operator@a[1]
    rhs=-float(operator@(base[1]-base[1,0]))
    return {
        "standard":template,
        "project_location":project(template,w,row,rhs,local["mean_row"]),
        "protected":project(template,w,row,rhs,local["protect"]),
    }


def admissible(local,x,move,flanks=True):
    if x is None or np.max(abs(x))>SETTINGS["max_peak_m"]:
        return None
    a=local["operator"]
    base=local["fit"]
    curves=local["base_curves"]+a@x
    fit=SOLVER.fit(curves[1])
    position=fit["position_m"]-base["position_m"]
    ratio=abs(fit["slope_change"]/base["slope_change"])
    if (abs(position-move)>SETTINGS["fit_tolerance_m"] or fit["slope_change"]*base["slope_change"]<=0. or
            not .75<=ratio<=1.25 or fit["gain"]<base["gain"]-.12):
        return None
    err=float(np.max(abs(local["protect"][:-1]@x)))
    if flanks and err>SETTINGS["max_new_flank_difference_m"]:
        return None
    sides=[]
    for y,b in zip(curves,local["side_fits"],strict=True):
        current=SOLVER.fit(y)
        sides.append(current["position_m"]-b["position_m"])
    return dict(position_m=float(position),peak_m=float(abs(x).max()),flank_change_m=err,
                side_positions_m=[float(a) for a in sides])


def solve_pair(local):
    for travel in TARGETS:
        opts={s:form_edits(local,s*travel) for s in (-1,1)}
        tests={s:admissible(local,opts[s]["protected"],s*travel) for s in (-1,1)}
        if all(v is not None for v in tests.values()):
            simple=max(max(abs(opts[s]["standard"])) for s in (-1,1))<=SETTINGS["max_peak_m"]
            location=max(max(abs(opts[s]["project_location"])) if opts[s]["project_location"] is not None else np.inf
                         for s in (-1,1))<=SETTINGS["max_peak_m"]
            if not simple:
                continue
            for k in ("standard","project_location","protected"):
                if k=="project_location" and not location:
                    opts[-1][k]=opts[1][k]=np.zeros_like(local["g"])
            return travel,opts,tests
    return None


def infer_patch(g,f,v,tensor,catalog):
    records=[]
    committed=[]
    drops=Counter()
    path=defaultdict(list)
    for r in catalog:
        if r["kind"]!="slope_break":
            continue
        a=region_data(g,f,v,r)
        if a is None or (r.get("path_m",0.)<30. and not r.get("agree",False)):
            drops["input_gate"]+=1
            continue
        pair=solve_pair(a)
        if pair is None:
            drops["cannot_realize_pair"]+=1
            continue
        travel,opts,tests=pair
        anchor=a["fit"]["position_m"]
        peer=a["source"]
        offset=peer["position_m"]-anchor
        sign=np.sign(a["fit"]["slope_change"])
        supported=peer["slope_change"]*sign>0. and peer["gain"]>=.45 and abs(offset)<=12.
        terrain=int(np.sign(offset)) if supported and abs(offset)>=.75*travel else 0
        vote=optical_choice(tensor,v,r,anchor,travel)
        here=optical_choice(tensor,v,r,anchor,travel,describe=True)
        outside=[optical_choice(tensor,v,r,anchor,travel,d,True) for d in MISMATCH]
        match=[(k,x) for k,x in enumerate(outside) if x is not None and here is not None
               and min(x[1],here[1])>1.e-8 and .5<=x[1]/here[1]<=2.]
        chosen=min(match,key=lambda k:abs(np.log(k[1][1]/here[1]))) if match else None
        key=r.get("line_id")
        action=dict(**r,local=a,opts=opts,pair_check=tests,terrain=terrain,travel=travel,
                    station_m=anchor,aligned=vote,off=None if chosen is None else chosen[1][0],
                    matched_exists=chosen is not None)
        path[key].append(action)
    eligible=[]
    for rows in path.values():
        rows.sort(key=lambda q:q["along_m"])
        aligned=oriented_majority(rows,"aligned")
        matched=oriented_majority(rows,"off")
        for r,x,y in zip(rows,aligned,matched,strict=True):
            terrain=r["terrain"]
            r["selections"]=dict(protected=terrain if x is None else x, terrain=terrain,
                                 reverse=terrain if x is None else -x,matched=terrain if y is None else y)
            eligible.append(r)
    updates={k:np.zeros_like(g,dtype=float) for k in ARMS if k!="base"}
    touched=np.zeros_like(v)
    for r in sorted(eligible,key=lambda p:(-p["rank"],*p["position"])):
        if len(records)>=SETTINGS["max_disjoint_actions"]:
            break
        picks=r["selections"]
        if not any(picks.values()):
            drops["all_hold"]+=1
            continue
        a=r["local"]
        roi=a["roi"]
        support=a["support"].reshape(a["shape"])
        if (touched[roi]&support).any():
            drops["overlap_fallback"]+=1
            continue
        touched[roi]|=support
        for k in updates:
            control=k if k in ("standard","project_location") else "protected"
            s=picks.get(k,picks["protected"])
            if s:
                vals=r["opts"][s][control]
                updates[k][roi]+=vals.reshape(a["shape"])
        committed.append(r)
        records.append({k:r[k] for k in ("position","normal","station_m","travel","matched_exists","selections","pair_check")})
    maps={"base":g,**{k:(g+z).astype(np.float32) for k,z in updates.items()}}
    checks=[]
    for r in committed:
        roi=r["local"]["roi"]
        own=r["local"]
        check={}
        for k in ("standard","project_location","protected","terrain","reverse","matched"):
            x=maps[k][roi].ravel().astype(float)-own["g"]
            fit=SOLVER.fit(own["base_curves"][1]+own["operator"][1]@x)
            check[k]=dict(cross_flank_change_m=float(np.max(abs(own["protect"][:-1]@x))),
                          displacement_m=float(fit["position_m"]-own["fit"]["position_m"]))
        checks.append(dict(position=r["position"],**check))
    return maps,dict(pairs=len(eligible),drops=dict(drops),used=records,after_composition=checks)

