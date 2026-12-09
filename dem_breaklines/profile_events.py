"""Profile sampling, discrete geometry and evaluation."""

import numpy as np

DISTANCE = np.arange(-40., 41., 4.)
CENTERS = np.arange(-16., 17., 4.)
TYPES = ("valley", "slope_break", "optical_edge")
MISSED = 32.


def trace(z, xy, normal, t=DISTANCE):
    from scipy.ndimage import map_coordinates

    pos = xy[:, :, None]+normal[:, :, None]*t/8.
    return map_coordinates(z, pos.transpose(1, 0, 2), order=1, mode="nearest")


LINE = np.column_stack((np.ones(len(DISTANCE)), DISTANCE))
DELTA = DISTANCE-CENTERS[:, None]
HINGE = np.stack((np.ones_like(DELTA), np.minimum(DELTA, 0), np.maximum(DELTA, 0)), axis=2)
INVERSE = np.linalg.pinv(HINGE)


def profile_fit(samples):
    coefficients = np.einsum("kij,nj->nki", INVERSE, samples)
    residual = samples[:,None,:]-np.einsum("kij,nkj->nki", HINGE, coefficients)
    hinge_loss = np.mean(np.square(residual), axis=2)
    flat = np.einsum("ij,nj->ni", np.linalg.pinv(LINE), samples)
    linear_loss = np.mean(np.square(samples-flat@LINE.T), axis=1)
    fraction = 1.-hinge_loss/np.maximum(linear_loss[:,None],1.e-10)
    left, right = coefficients[:,:,1], coefficients[:,:,2]
    break_size = right-left
    strength = np.abs(break_size)
    center = ((CENTERS-DISTANCE[0])/4.).astype(int)
    relief = np.minimum(samples[:,center-6],samples[:,center+6])-samples[:,center]
    valley = (left <= -.055) & (right >= .055) & (break_size >= .14) & (relief >= .8)
    angle = abs(np.rad2deg(np.arctan(right)-np.arctan(left)))
    slope_break = (left*right > 0.) & (np.minimum(abs(left),abs(right)) >= .03) & (strength >= .13) & (angle >= 7.)
    accepted = (fraction >= .35) & (linear_loss[:,None] >= .035)
    return dict(left=left, right=right, gain=fraction, level=linear_loss, straight_slope=flat[:,1],
                jump=break_size, strength=strength, valley=valley & accepted, slope_break=slope_break & accepted)


def summarize_fits(fit, which, strict=False):
    accepted = fit[which].copy()
    if strict:
        accepted &= (fit["gain"] >= .60) & (fit["strength"] >= .17) & (abs(CENTERS) <= 8.)
    value = np.where(accepted, fit["gain"], -np.inf)
    best = np.argmax(value,axis=1)
    points = np.arange(len(best))
    return (accepted.any(axis=1), CENTERS[best], fit["jump"][points,best], fit["gain"][points,best])


def fixed_properties(samples):
    left = (DISTANCE >= -28) & (DISTANCE <= -8)
    right = (DISTANCE >= 8) & (DISTANCE <= 28)
    left_fit = samples[:,left]@np.linalg.pinv(LINE[left]).T
    right_fit = samples[:,right]@np.linalg.pinv(LINE[right]).T
    depth = np.minimum(samples[:,DISTANCE == -24].ravel(),samples[:,DISTANCE == 24].ravel())-samples[:,DISTANCE==0].ravel()
    angle = np.abs(np.rad2deg(np.arctan(right_fit[:,1])-np.arctan(left_fit[:,1])))
    return depth, angle


def candidates(ref,rgb,valid):
    from scipy.ndimage import gaussian_filter

    p = np.arange(16,109,3)
    index = np.array(np.meshgrid(p,p,indexing="ij")).reshape(2,-1).T
    yy, xx = index.T
    sy,sx = np.gradient(gaussian_filter(ref, .85))
    dyy,dyx = np.gradient(sy)
    dxy,dxx = np.gradient(sx)
    cross = (dyx[yy,xx]+dxy[yy,xx])/2.
    curvature = np.stack((dyy[yy,xx],cross,cross,dxx[yy,xx]),axis=1).reshape(-1,2,2)
    eig,q = np.linalg.eigh(curvature)
    normal = q[np.arange(len(index)), :, np.argmax(abs(eig),axis=1)]
    tx = np.c_[-normal[:,1],normal[:,0]]
    lum = rgb.mean(axis=2)
    oy,ox = np.gradient(gaussian_filter(lum,.7))
    optical = np.hypot(oy[yy,xx],ox[yy,xx])
    optical_normal = np.column_stack((oy[yy,xx],ox[yy,xx]))/np.maximum(optical[:,None],1.e-9)
    traces = trace(ref,index,normal)
    fit = profile_fit(traces)
    parallel = [profile_fit(trace(ref,index+side*tx,normal)) for side in (-1.,1.)]
    lists = {}
    for kind in TYPES[:2]:
        good, delta, sign, strength = summarize_fits(fit,kind,strict=True)
        for neighbour in parallel:
            good2,p2,sign2,_ = summarize_fits(neighbour,kind)
            good &= good2 & (abs(p2-delta)<=12.) & (sign2*sign>0.)
        refined = index+normal*delta[:,None]/8.
        relative = trace(ref,refined,normal)
        checked = profile_fit(relative)
        found,on_center,direction,_ = summarize_fits(checked,kind)
        depth,angle = fixed_properties(relative)
        good &= found & (abs(on_center)<=4.)
        good &= depth>=.8 if kind=="valley" else angle>=7.
        good &= (trace(valid,refined,normal) > .999).all(axis=1)
        lists[kind] = [(float(abs(sign[i])*strength[i]),i,refined[i],normal[i],relative[i],
                        on_center[i], direction[i], opt_bin(checked["straight_slope"][i]),optical[i])
                       for i in np.flatnonzero(good)]
    false_trace = trace(ref,index,optical_normal)
    no_event = profile_fit(false_trace)
    clear = (optical>=np.quantile(optical,.8)) & (optical>.01) & (no_event["level"]<.045)
    clear &= (no_event["strength"].max(axis=1)<.065)
    clear &= (trace(valid,index,optical_normal) > .999).all(axis=1)
    lists["optical_edge"] = [(float(optical[i]), i, index[i], optical_normal[i], false_trace[i],0.,0.,
                             opt_bin(no_event["straight_slope"][i]),optical[i]) for i in np.flatnonzero(clear)]
    return lists


def opt_bin(slope):
    return int(np.digitize(abs(np.rad2deg(np.arctan(slope))), [5.,15.]))


def select(records):
    used = []
    accepted = {kind:[] for kind in TYPES}
    for category, values in records.items():
        bins = {row[7] for kind in TYPES[:2] for row in accepted[kind]}
        for row in sorted(values,key=lambda z: ((category!="optical_edge" or z[7] in bins),z[0],-z[1]),reverse=True):
            if all(np.linalg.norm(row[2]-xy)>=8. for xy in used):
                accepted[category].append(row)
                used.append(row[2])
            if len(accepted[category])==6:
                break
    return accepted


def event_scores(surface, rows):
    p = np.array([r["position"] for r in rows])
    n = np.array([r["direction"] for r in rows])
    curves = trace(surface,p,n)
    fit = profile_fit(curves)
    kind = np.array([r["kind"] for r in rows])
    delta = np.array([r["reference_center_m"] for r in rows])
    sign = np.array([r["reference_sign"] for r in rows])
    dep,ang = fixed_properties(curves)
    ref_dep,ref_ang = fixed_properties(np.array([r["reference_profile"] for r in rows]))
    scores = []
    types = {name:summarize_fits(fit,name) for name in TYPES[:2]}
    for i, row in enumerate(rows):
        label = kind[i]
        if label=="optical_edge":
            false = int(any(types[name][0][i] for name in TYPES[:2]))
            scores.append({"false_positive":false})
            continue
        good,center,direction,_ = types[label]
        complete = good[i] and direction[i]*sign[i]>0.
        score = {"detected":int(complete),"hit_within_8m":int(complete and abs(center[i]-delta[i])<=8.),
                 "location_penalty_m":float(abs(center[i]-delta[i])) if complete else MISSED}
        if label=="valley":
            score["depth_mae_m"] = float(abs(dep[i]-ref_dep[i]))
        else:
            score["slope_angle_change_mae_deg"] = float(abs(ang[i]-ref_ang[i]))
        scores.append(score)
    return scores


