"""Constrain both cross-sections of an overlapping breakline patch on one raster."""

from collections import Counter

import numpy as np

from .slope_break_placement import chosen, matched_score, robust_score
from .terrain_breakline_raster_solver import (SETTINGS, admissible, normalize_rows,
                                            region_data, row_operator, solve_pair)
from .terrain_structure_lines import proposed_edges

ARMS = ("terrain", "aligned", "reverse", "matched")
RULES = dict(max_neighbour_distance_m=44., min_normal_cos=.8660254,
             max_joined_members=2, constraint_residual=1.e-4, max_mean_drift_m=.0005)


def footprint(local, width):
    off = np.array([x.start for x in local["roi"]])
    xy = np.indices(local["shape"]).reshape(2, -1).T + off
    flat = xy[:, 0] * width + xy[:, 1]
    return flat, frozenset(flat[local["support"]].tolist())


def nominations(g, f, valid, tensor, catalog, threshold):
    nodes = []
    for row in sorted(catalog, key=lambda p: (-p["rank"], *p["position"])):
        if row["kind"] != "slope_break" or (row["path_m"] < 30. and not row["agree"]):
            continue
        local = region_data(g, f, valid, row)
        if local is None:
            continue
        paired = solve_pair(local)
        if paired is None:
            continue
        travel, cells, _ = paired
        anchor, peer = local["fit"], local["source"]
        dist = peer["position_m"] - anchor["position_m"]
        grounded = peer["slope_change"] * anchor["slope_change"] > 0. and peer["gain"] >= .45 and abs(dist) <= 12.
        terrain = int(np.sign(dist)) if grounded and abs(dist) >= .75 * travel else 0
        geom = dict(row, terrain=terrain, photo=robust_score(tensor, valid, row, anchor["position_m"], travel))
        shift = matched_score(tensor, valid, row, anchor["position_m"], travel)
        geom["matched_photo"] = (0. if shift is None
                                 else robust_score(tensor, valid, row, anchor["position_m"], travel, shift))
        aligned, changed = chosen(geom, threshold)
        matched, _ = chosen(geom, threshold, "matched_photo")
        picks = dict(terrain=terrain, aligned=aligned, reverse=-aligned if changed else terrain, matched=matched)
        flat, support = footprint(local, g.shape[1])
        nodes.append(dict(row=row, local=local, travel=travel, flat=flat, support=support, selections=picks,
                          individual={s: arr["protected"] for s, arr in cells.items()}))
    return nodes


def template(local, move):
    knot = local["fit"]["position_m"]
    distance = local["s"]
    span = np.array([-40., 40.])
    def shape(x):
        return np.maximum(x - knot - move, 0.) - np.maximum(x - knot, 0.)
    return (shape(distance) - np.interp(distance, span, shape(span))) * local["fit"]["slope_change"] * local["w"]


def joint_patch(g, nodes, signs):
    """Project a tapered proposal onto all location, flank and mean constraints."""
    where = np.unique(np.concatenate([n["flat"] for n in nodes]))
    baseline = g.ravel()[where].astype(float)
    weights = np.zeros(len(where))
    combined = np.zeros_like(weights)
    blend = np.zeros_like(weights)
    design, targets, indices = [], [], []
    for n, sign in zip(nodes, signs, strict=True):
        local = n["local"]
        at = np.searchsorted(where, n["flat"])
        indices.append(at)
        move = sign * n["travel"]
        op = row_operator(local["fit"]["position_m"] + move)
        station = op @ local["operator"][1]
        rhs = -float(op @ (local["base_curves"][1] - local["base_curves"][1, 0]))
        constraints = np.vstack((station, local["protect"]))
        extensive = np.zeros((len(constraints), len(where)))
        extensive[:, at] = constraints
        design.append(normalize_rows(extensive))
        targets.extend([rhs / max(np.linalg.norm(station), 1.e-10), *([0.] * len(local["protect"]))])
        w = local["w"]
        weights[at] = np.maximum(weights[at], w)
        blend[at] += w
        combined[at] += w * template(local, move)
    a = np.vstack(design)
    b = np.asarray(targets)
    guess = combined / np.maximum(blend, 1.e-10)
    aw = a * weights
    y = np.linalg.lstsq(aw @ a.T, b - a @ guess, rcond=1.e-9)[0]
    delta = guess + aw.T @ y
    if np.max(abs(a @ delta - b)) > RULES["constraint_residual"] or np.max(abs(delta)) > SETTINGS["max_peak_m"]:
        return None
    new_values = (baseline + delta).astype(np.float32)
    rendered = new_values.astype(float) - baseline
    checks = []
    for n, sign, at in zip(nodes, signs, indices, strict=True):
        local = n["local"]
        change = rendered[at]
        audit = admissible(local, change, sign * n["travel"])
        if audit is None:
            return None
        keep = local["mean_row"].ravel()
        mean = float(abs(change[keep].mean())) if keep.any() else 0.
        if mean > RULES["max_mean_drift_m"]:
            return None
        checks.append(dict(audit, displacement_m=audit["position_m"], mean_drift_m=mean, requested_m=sign * n["travel"]))
    return where, new_values, checks


def relationship(a, b, allow_bridge, g, f, valid):
    r, q = a["row"], b["row"]
    axis_match = float(np.dot(r["normal"], q["normal"]))
    if abs(axis_match) < RULES["min_normal_cos"]:
        return None
    if np.linalg.norm(np.asarray(r["position"]) - q["position"]) * 8. > RULES["max_neighbour_distance_m"]:
        return None
    if np.sign(r["jump"]) != np.sign(q["jump"]):
        return None
    if r["line_id"] != q["line_id"]:
        if not allow_bridge or not len(proposed_edges([r, q], g, f, valid)[0]):
            return None
    polarity = int(np.sign(axis_match))
    left, right = a["selections"]["aligned"], b["selections"]["aligned"]
    if left and right and left != polarity * right:
        return None
    return polarity


def pair_attempt(g, nodes, position_sign):
    requests = {arm:tuple(n["selections"][arm] for n in nodes) for arm in ARMS}
    pairs = ((1, position_sign), (-1, -position_sign))
    trials = {}
    for signs in dict.fromkeys((*pairs, *requests.values())):
        result = joint_patch(g, nodes, signs)
        if result is None:
            return None
        trials[signs] = result
    return {k:trials[v] for k,v in requests.items()}, [trials[s][2] for s in pairs]


def single_maps(g, selected):
    out = {a: g.copy() for a in ARMS}
    for n in selected:
        here = n["local"]["roi"]
        for k, sign in n["selections"].items():
            if sign:
                out[k][here] = (out[k][here] + n["individual"][sign].reshape(n["local"]["shape"])).astype(np.float32)
    return out


def eligible_row(n):
    row = n["row"]
    anchor = n["local"]["fit"]["position_m"]
    p = np.asarray(row["position"]) + np.asarray(row["normal"]) * anchor / 8.
    return dict(kind="slope_break", position=p.tolist(), normal=list(row["normal"]),
                line_id=int(row["line_id"]), jump=float(row["jump"]), travel_m=float(n["travel"]),
                selections=n["selections"])


def infer(g, f, valid, tensor, catalog, threshold, settings=("same_line", "bridge")):
    pools = nominations(g, f, valid, tensor, catalog, threshold)
    primary, excluded, support = [], [], set()
    limit = SETTINGS["max_disjoint_actions"]
    for i, n in enumerate(pools):
        if len(primary) == limit:
            break
        if n["support"] & support:
            excluded.append(i)
        else:
            primary.append(i)
            support.update(n["support"])
    selected = [pools[i] for i in primary]
    reference = single_maps(g, selected)
    rasters = {"base":g, **{f"greedy_{k}":z for k,z in reference.items()}}
    diagnostics = {"greedy":dict(rows=[eligible_row(n) for n in selected]),
                   "eligible_before_overlap":len(pools), "overlap_excluded":len(excluded)}
    for mode in settings:
        maps = {a:z.copy() for a,z in reference.items()}
        joined, complete, checked, committed = [], [], Counter(), []
        occupied = set(support)
        touched = set()
        for candidate in excluded:
            if len(primary) + len(joined) >= limit:
                break
            b = pools[candidate]
            conflicts = [i for i in primary if b["support"] & pools[i]["support"]]
            if len(conflicts) != 1:
                checked["multiple_incumbents"] += 1
                continue
            i = conflicts[0]
            a = pools[i]
            if i in touched or b["support"] & (occupied - a["support"]):
                checked["joined_footprint_overlap"] += 1
                continue
            polarity = relationship(a, b, mode == "bridge", g, f, valid)
            if polarity is None:
                checked["geometry_or_inconsistent_direction"] += 1
                continue
            tested = pair_attempt(g, (a,b), polarity)
            if tested is None:
                checked["infeasible_joint_projection"] += 1
                continue
            branch, symmetric = tested
            for k,(where, vals, _) in branch.items():
                # The union of bounding boxes can extend past constrained support.
                # Write only cells that either former patch could modify.
                active = np.isin(where, list(a["support"] | b["support"]))
                maps[k].ravel()[where[active]] = vals[active]
            joined.append(b)
            committed.append((a, b))
            occupied.update(b["support"])
            touched.add(i)
            complete.append(dict(anchor=eligible_row(a), neighbour=eligible_row(b),
                                 shared_pixels=len(a["support"] & b["support"]),
                                 same_line=a["row"]["line_id"]==b["row"]["line_id"],
                                 protection={k:v[2] for k,v in branch.items()}, bidirectional=symmetric))
        for records, members in zip(complete, committed, strict=True):
            for k in ARMS:
                for node, check in zip(members, records["protection"][k], strict=True):
                    local = node["local"]
                    realized = maps[k][local["roi"]].ravel().astype(float) - local["g"]
                    test = admissible(local, realized, check["requested_m"])
                    assert test is not None
                    np.testing.assert_allclose([test["position_m"], test["flank_change_m"]],
                             [check["displacement_m"], check["flank_change_m"]], atol=1.e-8, rtol=0.)
        rasters.update({f"{mode}_{k}":z for k,z in maps.items()})
        diagnostics[mode] = dict(rows=[*diagnostics["greedy"]["rows"], *[eligible_row(n) for n in joined]],
                                 groups=complete, drops=dict(checked))
    return rasters, diagnostics


