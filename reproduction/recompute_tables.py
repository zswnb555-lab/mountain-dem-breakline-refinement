"""Rebuild manuscript tables from the frozen French evaluation records."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

HERE = Path(__file__).resolve().parent
TERRAIN_METRICS = {
    "mae_m": "Elevation MAE (m)",
    "local_difference_mae_m": "Adjacent-cell difference MAE (m)",
    "location_penalty_m": "Discrete breakline location cost (m)",
    "through20_m": "Central 20 m difference MAE (m)",
}
PAIRED_METRICS = {
    "mae_m": "Elevation MAE",
    "location_penalty_m": "Discrete breakline location cost",
    "position_m": "Fitted breakline location cost",
    "through20_m": "Central 20 m height-difference MAE",
}
SOLVERS = {
    "joint": "Joint update",
    "cyclic": "Cyclic projection",
    "weighted_blend": "Weighted blend",
    "sequential_sum": "Sequential addition",
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def benchmark_scores(records, windows):
    by_method = defaultdict(dict)
    for record in records:
        method, window = record["method"], record["window"]
        if window in by_method[method]:
            raise ValueError(f"Duplicate benchmark score for {method} in {window}")
        by_method[method][window] = record
    if len(by_method) != 10:
        raise ValueError("Expected ten benchmark methods")
    for method, values in by_method.items():
        if set(values) != set(windows):
            raise ValueError(f"Unexpected window coverage for {method}")
        yield [method, *[
            f"{mean(float(row[key]) for row in values.values()):.3f}" for key in TERRAIN_METRICS
        ]]


def signed(value):
    if abs(value) < .0005:
        return "0.000"
    return f"{value:+.3f}".replace("-", "−")


def paired_effects(records, windows):
    groups = np.array(list(windows.values()))
    rng = np.random.default_rng(31708)
    strata = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    sample = np.column_stack([rng.choice(ids, size=(4000, len(ids)), replace=True) for ids in strata])
    by_base = defaultdict(dict)
    for row in records:
        base, window = row["base"], row["window"]
        if window in by_base[base]:
            raise ValueError(f"Duplicate paired score for {base} in {window}")
        by_base[base][window] = row
    for base in ("GLO-30 bicubic", "JSPSR"):
        if set(by_base[base]) != set(windows):
            raise ValueError(f"Unexpected paired window coverage for {base}")
    for key, label in PAIRED_METRICS.items():
        row = [label]
        for base in ("GLO-30 bicubic", "JSPSR"):
            change = np.array([float(by_base[base][window][key]) for window in windows])
            low, high = np.quantile(change[sample].mean(axis=1), [.025, .975])
            effect = float(change.mean())
            if key == "mae_m" and max(abs(effect), abs(low), abs(high)) < .001:
                row.append("<0.001 in magnitude")
            else:
                row.append(f"{signed(effect)} [{signed(low)}, {signed(high)}]")
        yield row


def solver_scores(records):
    groups = defaultdict(dict)
    for row in records:
        group = (row["cohort"], row["window"], row["group"], row["direction"])
        key = (row["experiment"], row["method"])
        if group in groups[key]:
            raise ValueError(f"Duplicate solver result in {key}")
        groups[key][group] = row
    shared = {
        group for group, row in groups["chains", "joint"].items() if row["solver_accept"] == "1"
    }
    for experiment, methods, count, label in (
        ("chains", tuple(SOLVERS), 148, "3-5 profiles"),
        ("pairs", ("joint", "cyclic"), 234, "Two-profile pairs"),
    ):
        reference_groups = groups[experiment, "joint"].keys()
        for method in methods:
            trials = groups[experiment, method]
            if len(trials) != count or trials.keys() != reference_groups:
                raise ValueError(f"Unmatched signed trial coverage for {experiment}/{method}")
            fallback_count = sum(int(row["fallback"]) for row in trials.values())
            if experiment == "pairs":
                passes = sum(int(row["solver_accept"]) for row in trials.values())
                drift = ""
            else:
                passes = sum(
                    row["fallback"] == "0"
                    and float(row["max_shift_error_m"]) <= .15
                    and float(row["max_flank_drift_m"]) <= .01
                    for row in trials.values()
                )
                drift = f"{1000 * median(float(trials[group]['earlier_profile_drift_m']) for group in shared):.3f}"
            timing = median(float(row["solve_ms"]) for row in trials.values())
            yield [label, SOLVERS[method], f"{passes}/{count} ({100 * passes / count:.1f}%)",
                   fallback_count, drift, f"{timing:.3f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the three rebuilt CSV tables.")
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=True)
    windows = {row["window"]: int(row["spatial_group"]) for row in read_csv(HERE / "lidar-windows.csv")}
    if len(windows) != 16 or len(set(windows.values())) != 4:
        raise ValueError("Expected 16 windows in four spatial groups")
    write_csv(output / "table04-method-comparison.csv", ["Method", *TERRAIN_METRICS.values()],
              benchmark_scores(read_csv(HERE / "table4-window-scores.csv"), windows))
    write_csv(output / "table04-paired-joint-effect.csv", ["Metric (m)", "GLO-30 bicubic", "JSPSR"],
              paired_effects(read_csv(HERE / "table4-paired-deltas.csv"), windows))
    write_csv(output / "table05-joint-performance.csv", [
        "Experiment", "Method", "Trials passing both criteria, n/N (%)", "Fallbacks",
        "Earlier-profile median drift (mm)", "Median method time (ms)",
    ], solver_scores(read_csv(HERE / "table5-signed-trials.csv")))
    print(f"Rebuilt Tables 4a, 4b, and 5 in {output}")


if __name__ == "__main__":
    main()
