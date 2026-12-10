"""Replay one frozen group and score against LiDAR profiles from the rebuilt window."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from dem_breaklines.demo_joint_breakline_solvers import compose, rebuild
from dem_breaklines.evaluation import costs
from dem_breaklines.profile_events import candidates, select
from dem_breaklines.terrain_joint_breakline import joint_patch

FIXTURE = Path(__file__).with_name("french-window.json")
FIELDS = ("position_m", "through20_m", "left20_m", "right20_m")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window_dir", type=Path)
    args = parser.parse_args()
    directory = args.window_dir
    spec = json.loads(FIXTURE.read_text(encoding="utf8"))
    with np.load(directory / "predictors.npz") as pixels:
        g, f, rgb, land = (pixels[k] for k in ("glo_cubic", "fab_bilinear", "rgb", "cover_valid10"))
    # Nearest 10 m cell when projecting the support to the 8 m grid.
    xy = (np.indices(g.shape) + .5) * .8 - .5
    valid = (map_coordinates(land.astype(np.uint8), xy, order=0, mode="nearest") == 1)
    valid &= (rgb != 0).any(axis=2) & np.isfinite(g) & np.isfinite(f)
    pair = rebuild(g, f, valid, spec["profiles"])
    if [m["travel"] for m in pair] != spec["travel_m"]:
        raise ValueError("Unexpected bidirectional travel for the frozen pair")
    directions = spec["directions"]
    shared = pair[0]["support"] & pair[1]["support"]
    single = compose(g, pair, directions, "greedy_single")[0]
    blend = compose(g, pair, directions, "weighted_blend")[0]
    projected = joint_patch(g, pair, directions)
    if projected is None:
        raise ValueError("Joint replay did not pass the writeback checks")
    where, updated, checks = projected
    active = sorted(pair[0]["support"] | pair[1]["support"])
    joint = g.copy()
    joint.ravel()[active] = updated[np.searchsorted(where, active)]

    # LiDAR is loaded only after all prediction grids have been constructed.
    with np.load(directory / "reference.npz") as archive:
        reference = archive["reference"]
    events = []
    for i, row in enumerate(select(candidates(reference, rgb, valid.astype(float)))["slope_break"], 1):
        _, _, position, normal, height, center, sign, _, _ = row
        events.append(dict(event=f"{spec['tile']}:slope_break:{i}", kind="slope_break",
                           position=position.tolist(), direction=normal.tolist(),
                           reference_profile=height.tolist(), reference_center_m=float(center),
                           reference_sign=float(sign)))
    rasters = {"base": g, "single": single, "blend": blend, "joint": joint}
    scores = {}
    for arm, raster in rasters.items():
        errors = raster[valid] - reference[valid]
        scores[arm] = dict(elevation_mae_m=float(np.mean(abs(errors))),
                           profiles={r["id"]: {k: r["metrics"][k] for k in FIELDS}
                                     for r in costs(raster, events, reference)})
    record = dict(window=spec["tile"], group=spec["group"], common_cells=int(valid.sum()),
                  shared_cells=len(shared), joint_changed_cells=int(np.count_nonzero(g != joint)),
                  joint_checks=checks, scores=scores,
                  array_sha256={k: sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in
                                dict(glo=g, fab=f, rgb=rgb, land=land, reference=reference, joint=joint).items()})
    expected = spec.get("expected")
    if expected:
        for k in ("common_cells", "shared_cells", "joint_changed_cells"):
            if expected[k] != record[k]:
                raise ValueError(f"Frozen count differs for {k}")
        for arm in scores:
            np.testing.assert_allclose(scores[arm]["elevation_mae_m"], expected["scores"][arm]["elevation_mae_m"],
                                       rtol=0, atol=.001)
            if scores[arm]["profiles"].keys() != expected["scores"][arm]["profiles"].keys():
                raise ValueError("Reference event roster differs")
            for key, metrics in scores[arm]["profiles"].items():
                np.testing.assert_allclose([metrics[k] for k in FIELDS],
                                           [expected["scores"][arm]["profiles"][key][k] for k in FIELDS],
                                           rtol=0, atol=.001)
    np.savez_compressed(directory / "replayed.npz", valid=valid, **rasters)
    (directory / "replay-scores.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(f"{record['window']} group {record['group']}: {len(events)} LiDAR profiles, "
          f"{len(shared)} shared cells, {record['joint_changed_cells']} changed cells.")

if __name__ == "__main__":
    main()
