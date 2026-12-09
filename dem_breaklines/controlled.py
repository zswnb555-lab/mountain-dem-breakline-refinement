"""Matched signed tests using the same writer and rollback as the paper."""
from statistics import median
from time import perf_counter_ns

import numpy as np

from .demo_joint_breakline_solvers import compose
from .terrain_breakline_projection import ITERATION_BUDGETS, assemble, collect, direct, iterative, raw_metrics, to_raster
from .terrain_joint_breakline import RULES, joint_patch

CAP = ITERATION_BUDGETS[-1]
METHODS = ("joint", "cyclic", "weighted_blend", "sequential_sum")


def timed(task, repeat=3):
    samples = []
    for _ in range(repeat):
        start = perf_counter_ns()
        result = task()
        samples.append((perf_counter_ns() - start) * 1.e-6)
    return result, median(samples)


def pair_scores(g, nodes, signs):
    result = {}
    for direction in (1, -1):
        moves = [direction * s for s in signs]
        system = assemble(g, nodes, moves)
        (values, joint), elapsed = timed(lambda: collect(system, direct(system)))
        joint["solve_ms"] = elapsed
        old = joint_patch(g, nodes, moves)
        if (old is not None) != joint["accept"] or (
            old is not None and (not np.array_equal(old[0], system.pixels)
                                 or not np.array_equal(old[1], values))
        ):
            raise AssertionError("The original direct method differs on the matched pair")

        iterations, elapsed = timed(lambda: iterative(system))
        cycle_scores = {}
        for cap, (update, cycles, _) in iterations.items():
            projected, audit = collect(system, update)
            audit["cycles"] = cycles
            audit["pixel_difference_vs_joint_m"] = (
                float(np.max(abs(projected - values))) if audit["accept"] and joint["accept"] else None
            )
            cycle_scores[str(cap)] = audit
        cycle_scores[str(CAP)]["iterate_ms"] = elapsed
        _, elapsed = timed(lambda: collect(system, iterative(system, (CAP,))[CAP][0]))
        cycle_scores[str(CAP)]["solve_ms"] = elapsed
        result[str(direction)] = dict(joint=joint, cyclic=cycle_scores)
    return result


def boundary(change):
    """Report change in adjacent-cell differences at the edited footprint and outer strip."""
    if not change.any():
        return 0.
    support = change != 0.
    samples = []
    for a, b, used_a, used_b in (
        (change[:, 1:], change[:, :-1], support[:, 1:], support[:, :-1]),
        (change[1:, :], change[:-1, :], support[1:, :], support[:-1, :]),
    ):
        cross = used_a ^ used_b
        if cross.any():
            samples.append(float(np.max(abs(a[cross] - b[cross]))))
    return max(samples, default=0.)


def earlier_shift(g, now, history, nodes):
    max_flank, max_location = 0., 0.
    for n, old in zip(nodes, history):
        local = n["local"]
        prior = old[local["roi"]].ravel().astype(float)
        present = now[local["roi"]].ravel().astype(float)
        baseline = g[local["roi"]].ravel().astype(float)
        max_flank = max(max_flank, float(np.max(abs(local["protect"][:-1] @ (present - prior)))))
        p = raw_metrics(local, present - baseline, 0.)["realized_m"]
        q = raw_metrics(local, prior - baseline, 0.)["realized_m"]
        max_location = max(max_location, abs(p - q))
    return dict(flank_m=max_flank, location_m=max_location)


def chain_scores(g, nodes, signs):
    result = {}
    for direction in (1, -1):
        moves = [direction * s for s in signs]
        first = nodes[0]
        initial = g.copy()
        initial.ravel()[first["flat"]] = g.ravel()[first["flat"]] + first["individual"][moves[0]]
        maps = dict.fromkeys(METHODS, initial)
        history = {key: [initial] for key in METHODS}
        stages = []
        for count in range(2, len(nodes) + 1):
            prefix, signed = nodes[:count], moves[:count]
            system, assembly_ms = timed(lambda: assemble(g, prefix, signed))
            stage = dict(profiles=count, assembly_ms=assembly_ms, methods={})
            for method in METHODS:
                if method in ("joint", "cyclic"):
                    project = (lambda: direct(system)) if method == "joint" else (
                        lambda: iterative(system, (CAP,))[CAP][0])
                    (values, audit), elapsed = timed(lambda: collect(system, project()))
                    fallback = not audit["accept"]
                    updated = maps[method] if fallback else to_raster(g, system, values)
                    residual = audit["residual"]
                    peak = audit["peak_m"]
                else:
                    def unconstrained():
                        if method == "weighted_blend":
                            return compose(g, prefix, signed, "weighted_blend")[0]
                        n = prefix[-1]
                        grid = maps[method].copy()
                        grid.ravel()[n["flat"]] += n["individual"][signed[-1]].astype(grid.dtype)
                        return grid

                    updated, elapsed = timed(unconstrained)
                    offset = updated.ravel()[system.pixels].astype(float) - system.base
                    residual = float(np.max(abs(system.matrix @ offset - system.target)))
                    peak = float(np.max(abs(offset)))
                    fallback = False

                offset = updated.ravel()[system.pixels].astype(float) - system.base
                audit_rows = [
                    raw_metrics(local, offset[idx], requested)
                    for (local, idx), requested in zip(system.traces, system.moves, strict=True)
                ]
                clean = (
                    not fallback and residual <= RULES["constraint_residual"]
                    and all(row["valid"] for row in audit_rows)
                )
                previous = earlier_shift(g, updated, history[method], prefix[:-1])
                edge = boundary(updated.astype(float) - g)
                stage["methods"][method] = dict(
                    accept=clean, fallback=fallback, rows=audit_rows, earlier=previous,
                    residual=residual, peak_m=peak, boundary_change_m=edge, solve_ms=elapsed,
                )
                maps[method] = updated
                history[method].append(updated)
            stages.append(stage)
        result[str(direction)] = stages
    return result
