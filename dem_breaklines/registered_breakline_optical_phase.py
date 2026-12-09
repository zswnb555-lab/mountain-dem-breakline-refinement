"""Measure a coherent normal image edge on the original or area-reduced optical grid."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .slope_break_placement import bank
from .terrain_structure_window import MISMATCH, optical_tensor, pull


RESOLUTION=(.5,2.,8.)
LANE=np.array([-16.,-8.,0.,8.,16.])
OFFSETS=np.arange(-14.,15.)
JITTERS=np.array([[0.,0.],[2.,0.],[-2.,0.],[0.,2.],[0.,-2.]])
SHIFTS=np.asarray(MISMATCH)*8.
PROTECTION=dict(search_m=12.,apertures_m=[2.,4.],minimum_lanes=3,maximum_lane_peak_spread_m=4.,
                aperture_agreement_m=3.,ratio_secondary_peak=1.10,minimum_edge_ratio=1.20,
                decision_margin_m=.2,maximum_jitter_spread_m=5.)


def family(raw):
    gray=raw.mean(axis=2,dtype=np.float32)/255.
    size=gray.shape[0]
    assert gray.shape==(size,size) and size%16==0
    return {pitch:gaussian_filter(
        gray.reshape(size//factor,factor,size//factor,factor).mean((1,3)),
        sigma=.9/pitch,mode="nearest") for pitch,factor in zip(RESOLUTION,(1,4,16),strict=True)}


def image_coords(row,shift,jit):
    n=np.asarray(row["normal"])
    t=n[::-1]*[-1.,1.]
    chosen=(np.asarray(row["position"])+.5)*8.+n*row["knot"]
    offsets=(chosen+shift+np.asarray(jit)+LANE[:,None,None]*t[None,None]+OFFSETS[None,:,None]*n[None,None])
    return offsets,n,t


def sample(image,xy,pitch):
    rc=xy/pitch-.5
    return map_coordinates(image,np.moveaxis(rc,-1,0),order=1,mode="nearest")


def response(image,mask,pitch,row,shift,jit):
    points,n,t=image_coords(row,np.asarray(shift),jit)
    if (np.any(points<4.) or np.any(points+4.>=np.asarray(mask.shape)*8.) or
            not (pull(mask,points/8.-.5)>.999).all()):
        return None
    values=[]
    for aperture in PROTECTION["apertures_m"]:
        normal=(sample(image,points+aperture*n,pitch)-sample(image,points-aperture*n,pitch))/(2*aperture)
        tangent=(sample(image,points+aperture*t,pitch)-sample(image,points-aperture*t,pitch))/(2*aperture)
        strength=np.sqrt(np.abs(normal)**2+.15*abs(tangent)**2)
        edge=abs(normal)/(np.percentile(strength,55)+.45*abs(tangent)+0.0005)
        values.append((normal,tangent,edge,float(np.median(strength))))
    return values


def peak(measured):
    indices=[]
    qualities=[]
    for normal,_,edge,_ in measured:
        selection=np.median(edge,axis=0)
        k=int(np.argmax(selection))
        if abs(OFFSETS[k])>PROTECTION["search_m"] or selection[k]<PROTECTION["minimum_edge_ratio"]:
            return None
        rival=selection[abs(OFFSETS-OFFSETS[k])>=5.].max()
        if selection[k]<PROTECTION["ratio_secondary_peak"]*rival:
            return None
        left=np.maximum(0,k-4)
        right=np.minimum(len(OFFSETS),k+5)
        lanes=edge[:,left:right]
        lateral=np.argmax(lanes,axis=1)+left
        dominant=np.sign(np.median(normal[:,k]))
        good=(np.sign(normal[np.arange(len(lateral)),lateral])==dominant)&(abs(lateral-k)<=3)
        if good.sum()<PROTECTION["minimum_lanes"]:
            return None
        if np.ptp(lateral[good])>PROTECTION["maximum_lane_peak_spread_m"]:
            return None
        indices.append(float(OFFSETS[k]))
        qualities.append(float(selection[k]))
    if abs(indices[0]-indices[1])>PROTECTION["aperture_agreement_m"]:
        return None
    return dict(position_m=float(np.average(indices,weights=qualities)),evidence=min(qualities))


def to_action(value,travel):
    if abs(value)<=.5*travel+PROTECTION["decision_margin_m"]:
        return 0
    return int(np.sign(value))


def infer(image,valid,pitch,row,shift=(0.,0.)):
    peaks=[]
    for jit in JITTERS:
        obs=response(image,valid,pitch,row,shift,jit)
        pick=None if obs is None else peak(obs)
        if pick is None:
            return None
        peaks.append(pick["position_m"])
    directions=[to_action(d,row["travel"]) for d in peaks]
    if (len(set(directions))!=1 or np.ptp(peaks)>PROTECTION["maximum_jitter_spread_m"]):
        return None
    return dict(action=directions[0],phase_m=peaks[0],range_m=[min(peaks),max(peaks)])


def pick_shift(image,mask,row):
    now=response(image,mask,.5,row,[0.,0.],[0.,0.])
    if now is None or now[0][3]<.0001:
        return None
    n,t,_,m=now[0]
    fraction=float(np.median(abs(n))/(np.median(abs(n))+np.median(abs(t))+1.e-9))
    targets=[]
    for shift in SHIFTS:
        obs=response(image,mask,.5,row,shift,[0.,0.])
        if obs is None:
            continue
        normal,tangent,_,value=obs[0]
        ratio=value/m
        if .5<=ratio<=2.:
            anisotropic=float(np.median(abs(normal))/(np.median(abs(normal))+np.median(abs(tangent))+1.e-9))
            targets.append((abs(np.log(ratio))+abs(fraction-anisotropic),tuple(shift.tolist())))
    return min(targets)[1] if targets else None


def image_decisions(views,valid,row):
    mask=valid.astype(np.float32)
    shift=pick_shift(views[.5],mask,row)
    out={}
    for pitch,key in zip(RESOLUTION,("native","scale2","scale8"),strict=True):
        on=infer(views[pitch],mask,pitch,row)
        wrong=None if shift is None else infer(views[pitch],mask,pitch,row,shift)
        out[key]=dict(on=on,wrong=wrong,
                      chosen=row["terrain"] if on is None else on["action"],
                      displaced=row["terrain"] if wrong is None else wrong["action"])
    return dict(scale=out,matching_offset_m=shift)


def legal(g,f,valid,rgb,catalog):
    return bank(g,f,valid,optical_tensor(rgb,valid),catalog)

