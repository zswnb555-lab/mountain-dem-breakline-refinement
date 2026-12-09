"""Run the synthetic example, matched solver replay or automatic breakline refinement."""
import argparse
import json
from pathlib import Path

import numpy as np

from .controlled import chain_scores, pair_scores
from .demo_joint_breakline_solvers import rebuild
from .terrain_joint_breakline import infer
from .terrain_structure_lines import predict_bank, serialize
from .terrain_structure_window import optical_tensor


def synthetic():
    row, col = np.indices((58, 58))
    distance = (col-27.3)*8.
    base = (530 + .14*distance + .31*np.maximum(distance,0.) + .07*row).astype(np.float32)
    secondary = (530 + .14*distance + .31*np.maximum(distance-1.5,0.) + .07*row).astype(np.float32)
    valid = np.ones(base.shape, bool)
    profiles = [{"position":[r+.15,27.3],"normal":[0.,1.],"jump":.31}
                for r in (22,26,30,34)]
    return base, secondary, valid, profiles


def validate_grid(base, secondary, valid):
    if base.ndim != 2 or min(base.shape) < 22 or base.shape != secondary.shape or base.shape != valid.shape:
        raise ValueError("g, f and valid must share a two-dimensional 8 m grid of at least 22 × 22 cells")
    if not valid.any() or not (np.isfinite(base[valid]).all() and np.isfinite(secondary[valid]).all()):
        raise ValueError("The valid grid mask must identify finite elevations in both rasters")


def recipe(base, secondary, valid, profiles, signs):
    validate_grid(base, secondary, valid)
    if not 2 <= len(profiles) <= 5 or len(signs) != len(profiles) or set(signs)-{-1,1}:
        raise ValueError("Provide 2–5 profiles and one +1 or -1 sign per profile")
    for profile in profiles:
        center,normal = (np.asarray(profile[k],dtype=float) for k in ("position","normal"))
        if center.shape != (2,) or normal.shape != (2,) or not np.isfinite(center).all() or not np.isclose(np.linalg.norm(normal),1.):
            raise ValueError("Each profile needs a finite row/column centre and a unit normal")
    nodes = rebuild(base,secondary,valid,profiles)
    shared=[len(a["support"] & b["support"]) for a,b in zip(nodes[:-1],nodes[1:],strict=True)]
    if not all(shared):
        raise ValueError("Consecutive profiles must share raster support")
    audit = (pair_scores if len(nodes)==2 else chain_scores)(base,nodes,signs)
    return {"shared_cells":shared,"travel_m":[float(n["travel"]) for n in nodes],"directions":audit}


def arrays(path):
    with np.load(path) as dataset:
        base,secondary=(np.asarray(dataset[k],np.float32) for k in ("g","f"))
        valid=np.asarray(dataset["valid"],bool)
        validate_grid(base,secondary,valid)
        base,secondary=(np.where(valid,z,0.) for z in (base,secondary))
    return base,secondary,valid


def refine(path,out,choice):
    base,secondary,valid=arrays(path)
    with np.load(path) as dataset:
        if "tensor" in dataset:
            tensor=np.asarray(dataset["tensor"],dtype=float)
            if tensor.shape!=(*base.shape,3) or not np.isfinite(tensor[valid]).all():
                raise ValueError("tensor must be a finite H × W × 3 array on valid cells")
            tensor=np.where(valid[...,None],tensor,0.)
        elif "rgb" in dataset:
            rgb=np.asarray(dataset["rgb"],dtype=float)
            if rgb.shape!=(*base.shape,3) or not np.isfinite(rgb[valid]).all() or rgb[valid].min()<0. or rgb[valid].max()>1.:
                raise ValueError("rgb must be H × W × 3 with values in [0, 1] on valid cells")
            tensor=optical_tensor(np.where(valid[...,None],rgb,0.),valid)
        elif choice=="terrain":
            tensor=np.zeros((*base.shape,3),dtype=float)
        else:
            raise ValueError("The aligned image choice requires rgb or tensor")
    banks,_=predict_bank(base,secondary,valid,("long_lines",))
    maps,audit=infer(base,secondary,valid,tensor,serialize(banks["long_lines"]),.008,("same_line",))
    output={k:np.where(valid,z,np.nan) for k,z in maps.items()}
    np.savez_compressed(out,valid=valid,selected=output[f"same_line_{choice}"],**output)
    return audit


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    command=cli.add_subparsers(dest="command",required=True)
    command.add_parser("demo",help="Run both signed directions on four synthetic profiles")
    replay=command.add_parser("replay",help="Compare solvers on a fixed overlapping group")
    replay.add_argument("grid",type=Path)
    replay.add_argument("geometry",type=Path)
    automatic=command.add_parser("refine",help="Nominate and update breaklines on an aligned 8 m grid")
    automatic.add_argument("grid",type=Path)
    automatic.add_argument("out",type=Path)
    automatic.add_argument("--choice",choices=("terrain","aligned"),default="aligned")
    args=cli.parse_args()
    if args.command=="demo":
        result=recipe(*synthetic(),[1]*4)
        for stages in result["directions"].values():
            if not stages[-1]["methods"]["joint"]["accept"]:
                raise RuntimeError("Synthetic chain did not pass the joint solver")
    elif args.command=="replay":
        spec=json.loads(args.geometry.read_text(encoding="utf8"))
        result=recipe(*arrays(args.grid),spec["profiles"],spec["forward"])
    else:
        if args.out.suffix.lower()!=".npz":
            cli.error("refine output must end in .npz")
        result=refine(args.grid,args.out,args.choice)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

