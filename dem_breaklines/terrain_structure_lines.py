"""Link automatic terrain proposals through independently supported intervening cross sections."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .terrain_structure_window import AXIS, E, KINDS, fit_bank, normals, proposal_bank, pull


PITCH = 8.
NOMINATE = dict(step=2, sigma=(0.,1.4), min_edge_m=12., max_edge_m=42.,
                max_cross_deg=32., max_normal_deg=35., max_bridge_offset_m=8.)
RULES = {
    "power": dict(length=0., bridge=0., support=0., verified=False),
    "lines": dict(length=.52, bridge=.22, support=.16, verified=False),
    "long_lines": dict(length=.78, bridge=.35, support=.17, verified=False),
    "verified_lines": dict(length=.85, bridge=.50, support=.22, verified=True),
}


def dense_nodes(g,f,valid):
    rows,cols=np.meshgrid(np.arange(9,g.shape[0]-9,NOMINATE["step"]),
                         np.arange(9,g.shape[1]-9,NOMINATE["step"]),indexing="ij")
    seeds=np.column_stack((rows.ravel(),cols.ravel()))
    safe=pull(valid.astype(float),seeds)>.999
    seeds=seeds[safe]
    bank=[]
    for name,z in (("glo",g),("fab",f)):
        for sigma in NOMINATE["sigma"]:
            feature=gaussian_filter(z,sigma) if sigma else z
            n=normals(feature,seeds)
            for kind in KINDS:
                ok,d,jump,gain=fit_bank(z,seeds,n,kind)
                strength=np.abs(jump)
                use=ok & (abs(d)<=12.) & (gain>=.51) & (strength>=.137)
                p=seeds[use]+n[use]*d[use,None]/PITCH
                a=n[use]
                direction=a[:,::-1]*[-1.,1.]
                cross=p[:,None,None]+a[:,None,None]*AXIS[None,None,:,None]/PITCH+direction[:,None,None]*np.array([-8.,0.,8.])[None,:,None,None]/PITCH
                area=(pull(valid.astype(float),cross)>.999).all(axis=(1,2))
                peer=fit_bank(f if name=="glo" else g,p,a,kind)
                agree=peer[0] & (abs(peer[1])<=12.) & (peer[2]*jump[use]>0)
                for i in np.flatnonzero(area):
                    bank.append(dict(kind=kind,position=p[i],normal=a[i],jump=float(jump[use][i]),
                                     power=float(gain[use][i]*strength[use][i]),agree=bool(agree[i]),source=name))
    out=[]
    for kind in KINDS:
        q=[v for v in bank if v["kind"]==kind]
        if not q:
            continue
        loc=np.array([v["position"] for v in q])
        close=cKDTree(loc).query_ball_point(loc,1.)
        normals0=np.array([v["normal"] for v in q])
        jump_sign=np.sign([v["jump"] for v in q])
        ignored=np.zeros(len(loc),bool)
        for i in sorted(range(len(q)),key=lambda k:(-q[k]["power"],-q[k]["agree"],*loc[k])):
            if ignored[i]:
                continue
            out.append(q[i])
            near=np.array(close[i],int)
            ignored[near[(abs(normals0[near]@normals0[i])>=.86)&(jump_sign[near]==jump_sign[i])]]=True
    return out


def proposed_edges(nodes,g,f,valid):
    positions=np.array([q["position"] for q in nodes])
    norms=np.array([q["normal"] for q in nodes])
    pairs=cKDTree(positions).query_pairs(NOMINATE["max_edge_m"]/PITCH,output_type="ndarray")
    if len(pairs)==0:
        return pairs,np.zeros((0,2),bool),np.empty(0),np.empty(0)
    u,v=pairs.T
    diff=positions[v]-positions[u]
    length=np.linalg.norm(diff,axis=1)
    delta=diff/np.maximum(length[:,None],1.e-8)
    tang=norms[:,::-1]*[-1.,1.]
    dot_l=(delta*tang[u]).sum(1)
    dot_r=(-delta*tang[v]).sum(1)
    sameness=np.abs((norms[u]*norms[v]).sum(1))
    use=(length*PITCH>=NOMINATE["min_edge_m"])&(sameness>=np.cos(np.deg2rad(NOMINATE["max_normal_deg"])))
    use &= np.minimum(abs(dot_l),abs(dot_r))>=np.cos(np.deg2rad(NOMINATE["max_cross_deg"]))
    use &= np.sign([nodes[i]["jump"] for i in u])==np.sign([nodes[i]["jump"] for i in v])
    pairs=pairs[use]
    u,v=pairs.T
    same=np.sign((norms[u]*norms[v]).sum(1))
    axes=norms[u]+same[:,None]*norms[v]
    axes/=np.maximum(np.linalg.norm(axes,axis=1)[:,None],1.e-8)
    probes=positions[u,None,:]+np.array([.25,.5,.75])[None,:,None]*(positions[v]-positions[u])[:,None,:]
    axis=np.repeat(axes,3,axis=0)
    coords=probes.reshape(-1,2)
    bridge=np.zeros((len(u),3),bool)
    two_sources=np.zeros((len(u),3),bool)
    expected=np.repeat([np.sign(nodes[i]["jump"]) for i in u],3)
    for i,raster in enumerate((g,f)):
        passed,loc,sgn,_=fit_bank(raster,coords,axis,nodes[0]["kind"])
        passed &= (abs(loc)<=NOMINATE["max_bridge_offset_m"]) & (sgn*expected>0.)
        passed &= pull(valid.astype(float),coords+axis*loc[:,None]/PITCH)>.999
        good=passed.reshape(-1,3)
        if i:
            two_sources=bridge & good
        bridge |= good
    bending=2.-abs(dot_l[use])-abs(dot_r[use])
    bridge_quality=(bridge.mean(1)+.33*two_sources.mean(1))/1.33
    cost=length[use]*PITCH/42.+2.5*bending+1.4*(1.-bridge_quality)
    side=np.column_stack((dot_l[use]>0.,dot_r[use]>0.))
    connected=bridge[:,1]&(bridge.sum(1)>=2)
    return pairs[connected],side[connected],cost[connected],bridge_quality[connected]


def join(nodes,pairs,sides,cost,quality,strong):
    adjacency=[{} for _ in nodes]
    free=np.ones((len(nodes),2),bool)
    for ix in np.argsort(cost,kind="stable"):
        i,j=pairs[ix]
        s,t=sides[ix].astype(int)
        if free[i,s] and free[j,t] and (not strong or quality[ix]>=.57):
            adjacency[i][j]=quality[ix]
            adjacency[j][i]=quality[ix]
            free[i,s]=free[j,t]=False
    paths=[]
    visited=set()
    for i in sorted(range(len(nodes)),key=lambda j:(len(adjacency[j]),*nodes[j]["position"])):
        if i in visited:
            continue
        path=[]
        edge_support=[]
        j=i
        while j not in visited:
            visited.add(j)
            path.append(j)
            neighbor=next((k for k in adjacency[j] if k not in visited),None)
            if neighbor is None:
                break
            edge_support.append(adjacency[j][neighbor])
            j=neighbor
        xy=np.asarray([nodes[k]["position"] for k in path])
        along=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1)*PITCH)]
        paths.append((path,along,edge_support))
    return paths


def enhanced(lines,rule):
    candidates=[]
    for k,path,along,support in lines:
        length=float(along[-1])
        if support:
            edge=float(np.mean(support))
        else:
            edge=0.
        for i,node in enumerate(path):
            if rule["verified"] and (length<32. or len(path)<3) and not node["agree"]:
                continue
            bilateral=min(along[i],length-along[i])
            line_bonus=(.65*min(length/90.,1.)+.35*min(bilateral/28.,1.))
            rank=np.log1p(node["power"]/.17)
            rank+=rule["length"]*line_bonus+rule["bridge"]*edge+rule["support"]*node["agree"]
            candidates.append(dict(**node,rank=float(rank),line_id=k,along_m=float(along[i]),
                                   path_m=length,bridge=float(edge)))
    return candidates


def select(candidates,tag,shape,quota=None):
    pixels=shape[0]*shape[1]
    limit=max(1,int(np.ceil(64*pixels*PITCH**2/1.e6))) if quota is None else quota
    seen=defaultdict(list)
    answer=[]
    for p in sorted(candidates,key=lambda q:(-q["rank"],-q["power"],*q["position"])):
        kind=p["kind"]
        if quota is not None and len(seen[kind])>=quota:
            continue
        xy=p["position"]
        if any(np.linalg.norm(xy-p0)*PITCH<24. for p0 in seen[kind]):
            continue
        seen[kind].append(xy)
        answer.append(p)
        if len(answer)>=limit*(2 if quota is not None else 1):
            break
    return answer


def predict_bank(g,f,valid,variants=tuple(RULES)):
    dense=dense_nodes(g,f,valid)
    edges={}
    for kind in KINDS:
        subset=[p for p in dense if p["kind"]==kind]
        if subset:
            edges[kind]=(subset,*proposed_edges(subset,g,f,valid))
    frozen,_=proposal_bank(g,g,f,valid)
    result={"frozen":frozen}
    graph={}
    for name in variants:
        rule=RULES[name]
        lines=[]
        for kind,values in edges.items():
            nodes,links,sides,cost,quality=values
            for path,along,support in join(nodes,links,sides,cost,quality,rule["verified"]):
                lines.append((len(lines),[nodes[i] for i in path],along,support))
        graph[name]=lines
        result[name]=select(enhanced(lines,rule),name,g.shape)
    return result,graph


def serialize(rows):
    return [{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in q.items()} for q in rows]

