# Joint breakline relocation for refining digital elevation models in mountainous terrain

This repository contains the reference implementation for refining terrain breaklines on a shared 8 m raster. The joint solver assigns one elevation increment to each shared cell, realizes a prescribed displacement, retains protected flank height differences and checks the refitted breakline before accepting the update.

## Quick start

Use Python 3.11 or newer. Install the package from this directory.

    python -m pip install .
    python -m dem_breaklines demo

The demo builds an analytical slope with four overlapping cross-profiles. It evaluates both signed directions and reports the direct joint solution, cyclic projection, weighted blending and sequential addition at every insertion. Check the displacement error, flank drift, fallback flag and shared-cell count. The demo illustrates the algorithm. The paper's trial counts and timing results come from the archived study windows.

On this example, successive profiles share 34 cells and request 2 m of travel per profile in each signed direction. The direct joint and cyclic solvers pass at all three insertion steps in both directions without fallback. Runtime values depend on the machine. The example runs on a CPU and requires no external data.

## Apply the method

    python -m dem_breaklines refine window.npz refined.npz --choice aligned
    python -m dem_breaklines refine window.npz terrain_only.npz --choice terrain

All inputs must already share a north-up 8 m grid and the same vertical datum. The program preserves the input indexing and returns a NumPy raster. Use the source georeferencing when writing it to GeoTIFF. Process separate windows with sufficient surrounding terrain to support the profile operators.

| NPZ array | Contents |
| --- | --- |
| g | H × W base DEM in metres |
| f | H × W secondary DEM in metres, aligned with g |
| valid | H × W Boolean common valid-data mask |
| rgb | Optional H × W × 3 orthophoto RGB in [0, 1] on the analysis grid |
| tensor | Optional H × W × 3 guidance tensor in the component order produced by optical_tensor. When provided, it takes precedence over rgb. |

Use RGB with the aligned image arm, or supply the precomputed 0.5 m-derived directional features on the 8 m support. Terrain-only deployment can run without optical data. The frozen configuration uses the long_lines catalogue, the same_line grouping rule and the optical threshold 0.008. The selected array is the requested output. The NPZ also contains the comparative arms and their common validity mask.

## Reproduce a fixed solver comparison

    python -m dem_breaklines replay window.npz group.json

Provide 2–5 ordered profiles in group.json. Each profile gives position and normal as [row, column], plus the signed slope jump as jump. The normal is a unit vector. The forward array contains one signed direction per profile, with entries +1 or -1. The program derives feasible travel from the two source DEMs, uses the same feasible steps for all writers, and evaluates both physical directions. See the [reproduction guide](reproduction/README.md) for the fixed group roster, French window manifest, archived score records and the command to regenerate Tables 4 and 5.

## Repository map

- dem_breaklines/terrain_breakline_projection.py contains the direct and cyclic shared-cell projections and post-write fit checks.
- dem_breaklines/terrain_joint_breakline.py contains candidate admission, pair grouping, update application and fallback.
- dem_breaklines/terrain_structure_lines.py and dem_breaklines/registered_breakline_optical_phase.py contain terrain-candidate and directional-image routines.
- dem_breaklines/controlled.py reproduces the matched pair and connected-profile comparisons for supplied groups.
- dem_breaklines/evaluation.py contains independent-reference profile scoring and the classical guided-filter baseline.

The numerical code is extracted from the manuscript workflow. Archive-specific acquisition and paths have been removed. Paper-scale replication requires the original aligned DEMs, optical data, case rosters and independent reference elevations. The repository provides the code, the analytical example and the records used to tabulate the French benchmarks. Access to the restricted field inputs follows the data holders' terms. The manuscript cites the public inputs and the third-party JSPSR model.

## License

The algorithm source code and accompanying synthetic example are distributed under the [MIT License](LICENSE). Third-party software and datasets are subject to their own terms.
