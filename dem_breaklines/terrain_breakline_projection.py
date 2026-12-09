"""Compare direct and cyclic weighted projection for identical DEM constraints."""

from dataclasses import dataclass

import numpy as np

from .terrain_breakline_raster_solver import SETTINGS, admissible, normalize_rows, row_operator
from .terrain_joint_breakline import RULES, template

SVD_RCOND = 1.e-9
ITERATION_BUDGETS = (4,16,64,256,1024)


@dataclass
class SharedSystem:
    pixels: np.ndarray
    base: np.ndarray
    matrix: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    guess: np.ndarray
    traces: list
    blocks: list
    moves: tuple


def assemble(g, nodes, signs):
    """Use the same weighted objective and station/flank equations as joint_patch."""
    where = np.unique(np.concatenate([n["flat"] for n in nodes]))
    height = g.ravel()[where].astype(float)
    weight = np.zeros(len(where))
    blend = np.zeros(len(where))
    initial = np.zeros(len(where))
    matrices, targets, traces, blocks = [], [], [], []
    moves = tuple(s*n["travel"] for n,s in zip(nodes,signs,strict=True))
    first = 0
    for node, move in zip(nodes,moves,strict=True):
        local = node["local"]
        at = np.searchsorted(where,node["flat"])
        op = row_operator(local["fit"]["position_m"]+move)
        station = op @ local["operator"][1]
        rhs = -float(op @ (local["base_curves"][1]-local["base_curves"][1,0]))
        block = np.vstack((station,local["protect"]))
        matrix = np.zeros((len(block),len(where)))
        matrix[:,at] = block
        matrices.append(normalize_rows(matrix))
        targets.extend([rhs/max(np.linalg.norm(station),1.e-10),*([0.]*len(local["protect"]))])
        blocks.append(slice(first,first+len(block)))
        first += len(block)
        w = local["w"]
        weight[at] = np.maximum(weight[at],w)
        initial[at] += w * template(local,move)
        blend[at] += w
        traces.append((local,at))
    guess = initial/np.maximum(blend,1.e-10)
    return SharedSystem(where,height,np.vstack(matrices),np.asarray(targets),weight,guess,traces,blocks,moves)


def direct(s):
    weighted = s.matrix*s.weight
    step = np.linalg.lstsq(weighted @ s.matrix.T, s.target-s.matrix @ s.guess,rcond=SVD_RCOND)[0]
    return s.guess+weighted.T @ step


def iterative(s, budgets=ITERATION_BUDGETS):
    """Project onto each complete profile's affine constraint set cyclically.

    In the common weight metric, feasible affine sets share the same minimum
    update as the joint projection. Precompute each block factorization once.
    """
    projectors=[]
    for span in s.blocks:
        a,b=s.matrix[span],s.target[span]
        weighted=a*s.weight
        gram=weighted @ a.T
        gain=np.linalg.lstsq(gram,weighted,rcond=SVD_RCOND)[0].T
        projectors.append((a,b,gain))
    delta=s.guess.copy()
    output={}
    last=0
    exact=None
    for need in budgets:
        initial=last
        if exact is None:
            for i in range(last+1,need+1):
                for a,b,gain in projectors:
                    delta += gain @ (b-a @ delta)
                if np.max(abs(s.matrix @ delta-s.target)) <= RULES["constraint_residual"]:
                    exact=i
                    break
            last=exact if exact is not None else need
        output[need]=(delta.copy(),last,last-initial)
    return output


def raw_metrics(local, change, request):
    curve=local["base_curves"][1]+local["operator"][1] @ change
    from .terrain_breakline_raster_solver import SOLVER
    root=SOLVER.fit(curve)
    move=float(root["position_m"]-local["fit"]["position_m"])
    select=local["mean_row"].ravel()
    mean=float(abs(change[select].mean())) if select.any() else 0.
    flank=float(np.max(abs(local["protect"][:-1] @ change)))
    valid=admissible(local,change,request) is not None and mean <= RULES["max_mean_drift_m"]
    return dict(realized_m=move,requested_m=float(request),position_error_m=float(abs(move-request)),
                flank_m=flank,mean_m=mean,valid=valid)


def collect(s, delta):
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite projection")
    residual=float(np.max(abs(s.matrix @ delta-s.target)))
    peak=float(np.max(abs(delta)))
    raster=(s.base+delta).astype(np.float32)
    diff=raster.astype(float)-s.base
    records=[raw_metrics(local,diff[idx],request) for (local,idx),request in zip(s.traces,s.moves,strict=True)]
    ok=(residual<=RULES["constraint_residual"] and peak<=SETTINGS["max_peak_m"]
        and all(r["valid"] for r in records))
    return raster,dict(accept=ok,residual=residual,peak_m=peak,samples=records)


def to_raster(g,s,values):
    out=g.copy()
    out.ravel()[s.pixels]=values
    return out

