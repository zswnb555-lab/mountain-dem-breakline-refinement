"""Reproduce all writeback solvers on one fixed pair of overlapping profiles."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .terrain_breakline_raster_solver import SETTINGS, SOLVER, admissible, region_data, solve_pair
from .terrain_joint_breakline import footprint, joint_patch

METHODS = ("greedy_single", "sequential_sum", "weighted_blend", "joint")


def rebuild(g, f, valid, rows):
    members = []
    for row in rows:
        local = region_data(g,f,valid,row)
        assert local is not None
        found = solve_pair(local)
        assert found is not None
        travel, options, _ = found
        flat,support = footprint(local,g.shape[1])
        members.append(dict(local=local,travel=travel,flat=flat,support=support,
                            individual={s:v["protected"] for s,v in options.items()}))
    assert members[0]["support"] & members[1]["support"]
    return members


def compose(g, pair, directions, arm):
    if arm == "joint":
        out=joint_patch(g,pair,directions)
        if out is not None:
            where, value, _=out
            m=g.copy()
            m.ravel()[where]=value
            return m,False
        arm="greedy_single"
        failed=True
    else:
        failed=arm=="greedy_single"
    if arm=="weighted_blend":
        weights=np.zeros_like(g,dtype=np.float64)
        edits=np.zeros_like(weights)
        for node,direction in zip(pair,directions,strict=True):
            local=node["local"]
            roi=local["roi"]
            weight=local["w"].reshape(local["shape"])
            edits[roi]+=node["individual"][direction].reshape(local["shape"])*weight
            weights[roi]+=weight
        return (g+edits/np.maximum(weights,1.e-10)).astype(np.float32),failed
    residual=np.zeros_like(g,dtype=np.float64)
    span=1 if arm=="greedy_single" else 2
    for node,direction in zip(pair[:span],directions[:span],strict=True):
        local=node["local"]
        residual[local["roi"]]+=node["individual"][direction].reshape(local["shape"])
    return (g+residual).astype(np.float32),failed


def constraints(g,m,pair,directions,fallback):
    rows=[]
    for i,(node,s) in enumerate(zip(pair,directions,strict=True)):
        local=node["local"]
        offset=m[local["roi"]].ravel().astype(float)-local["g"]
        before=local["fit"]["position_m"]
        now=SOLVER.fit(local["base_curves"][1]+local["operator"][1]@offset)
        goal=s*node["travel"]
        rows.append(dict(requested_m=goal,achieved_m=float(now["position_m"]-before),
              position_error_m=float(abs(now["position_m"]-before-goal)),
              flank_drift_m=float(np.max(abs(local["protect"][:-1]@offset))),
              allowed=admissible(local,offset,goal) is not None and not (fallback and i==1)))
    return rows


def run_pair(g, members, axis, repeats):
    output={}
    for sign,dirs in (("forward",(1,axis)),("reverse",(-1,-axis))):
        result={}
        for arm in METHODS:
            z,fallback=compose(g,members,dirs,arm)
            elapsed=[]
            for _ in range(repeats):
                t=perf_counter_ns()
                compose(g,members,dirs,arm)
                elapsed.append((perf_counter_ns()-t)*1.e-6)
            result[arm]=dict(fallback=fallback, median_compose_ms=median(elapsed),
                             checks=constraints(g,z,members,dirs,fallback))
        output[sign]=result
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture",type=Path)
    parser.add_argument("--repeat",type=int,default=20)
    args=parser.parse_args()
    if args.repeat<=0:
        parser.error("--repeat must be positive")
    with args.fixture.with_suffix(".json").open(encoding="utf-8") as handle:
        cfg=json.load(handle)
    with np.load(args.fixture) as data:
        g,f,v=(data[k] for k in ("g","f","valid"))
    rows=cfg["rows"]
    polarity=int(np.sign(np.dot(rows[0]["normal"],rows[1]["normal"])))
    members=rebuild(g,f,v,rows)
    print(json.dumps(dict(case=cfg["tile"],shared_pixels=len(members[0]["support"]&members[1]["support"]),
                          thresholds=SETTINGS, arms=run_pair(g,members,polarity,args.repeat)),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    main()

