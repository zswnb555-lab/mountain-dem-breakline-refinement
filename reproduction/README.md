# Reproducing the French benchmark tables

Run this command from the repository root after installing the package as described in the main README.

    python reproduction/recompute_tables.py --out rebuilt

It regenerates Tables 4a, 4b and 5 from the frozen French evaluation records. No raster download, model inference or network connection is needed for the tabulation. The expected results include 147/148 final chain passes for the joint method, 74/148 for weighted blending and 230/234 two-profile passes for both constrained solvers. The observed timings are archived measurements.

| File | Contents |
| --- | --- |
| lidar-windows.csv | Sixteen 1 km x 1 km windows in EPSG:2154, spatial groups, common-mask cell counts, nearest nominal DFC30 boundary distances, archived IGN requests and SHA-256 fingerprints |
| table4-window-scores.csv | Ten methods on each of the 16 common LiDAR windows. All metrics are in metres. |
| table4-paired-deltas.csv | Updated-minus-base differences for four metrics, by window and base DEM. All values are in metres. |
| table5-signed-trials.csv | Final insertion outcomes of 74 chains and the outcomes of 117 pairs, with both displacement directions. Displacement error, flank drift and earlier-profile drift are in metres. Timings are in milliseconds. |
| controlled-groups.json | Ordered profiles and forward directions for the 191 controlled group geometries in the two French archives. The stable key is experiment, cohort, window and zero-based group. |

Table 4a gives each window equal weight. Table 4b uses 4,000 bootstrap draws, sampling windows with replacement within each of the four spatial groups. NumPy random seed 31708 fixes the draws. An incompatible or missed break contributes a 32 m location cost. Table 5 applies a displacement error tolerance of 0.15 m and a flank-drift tolerance of 0.01 m to final chain outcomes without fallback. Earlier-profile median drift is evaluated on the same joint-accepted chain trials for all four methods. The pair rows use the archived solver acceptance status. The median timing includes all recorded trials for the corresponding row.

## Input provenance

The French benchmark uses [IGN BD ORTHO](https://www.data.gouv.fr/datasets/bd-ortho-r) and [IGN LiDAR HD terrain models](https://www.data.gouv.fr/datasets/mnt-lidar-hd), both published by IGN under the Licence Ouverte 2.0. The manifest preserves source request URLs and hashes for the exact archived extracts. The services can return revised data. Additional inputs are [Copernicus GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM), [FABDEM V1-2](https://doi.org/10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn) and the original [two-branch image-guided 8 m JSPSR checkpoint](https://github.com/xandercai/JSPSR#pretrained-models). The JSPSR checkpoint used in the paper has SHA-256 6e6e80bdcb6f1930a2ff4c4e38754f220be250abca741f835d1ccbeb5ff42189.

For the training-footprint check, we took the 3,981 BDORTHO member names in the published [DFC30 v3 archive](https://doi.org/10.5281/zenodo.18426236). Each filename encodes the northwest kilometre coordinates in Lambert-93. We used these coordinates to construct the nominal 1 km square footprints and calculated the minimum Euclidean boundary separation from each of the 16 evaluation rectangles. The smallest distance is approximately 115 km.

The input arrays for raster reruns use a common north-up 8 m grid and consistent vertical heights. The French workflow reconciles EGM2008 and the French height reference using the EGM2008 and RAF20 correction grids. It aggregates the LiDAR ground model to the scoring grid and applies the common valid-land mask. To replay one controlled group with the archived aligned arrays packaged as window.npz, save the selected object from controlled-groups.json as group.json and run the following command.

    python -m dem_breaklines replay window.npz group.json

The replay recomputes profile operators and feasible travel on the supplied raster and reports per-profile checks for both directions. An end-to-end raster rerun requires assembling the source rasters and restoring the aligned inputs and reference masks. The commands here cover tabulation from the archived score records and replay with a supplied aligned window. The original deployment orthophotography and RTK survey records remain subject to the data holders' terms. This directory contains coordinates, provenance and derived records for the French experiments. The repository's MIT license applies to the author-owned code and accompanying synthetic example. Third-party source data and model weights retain the provider terms.

## End-to-end replay of one real window

The replay uses one frozen pair in the first archived fresh French window,
`fresh1-893000-6468000` group 0. It reconstructs aligned inputs and masks from
provider rasters, writes the prescribed moves of -2.0 and -0.5 m, and extracts
six independent LiDAR reference profiles from the rebuilt DTM. The fixture
stores candidate geometry, provider links, source SHA-256 values and expected
scores. Obtain the unchanged IGN JPEG and GeoTIFF extracts and the four
elevation and correction grids listed in [french-window.json](french-window.json).
The FABDEM download is the V1-2 tile N45E005. Use the filenames from the manifest
or substitute your local file paths in the command.

Run the alignment with a GDAL Python environment that provides NumPy and
`osgeo.gdal`. Use `--worldcover-provider` to read the listed ESA WorldCover
source by range request, or `--worldcover PATH` for the same native tile on disk.

```text
python reproduction/prepare_french_window.py --ortho fresh1-893000-6468000-ortho-05m.jpg --lidar fresh1-893000-6468000-lidar-dtm-1m.tif --glo glo30-native.tif --fab N45E005_FABDEM_V1-2.tif --egm2008 egm2008-nga-full.tif --raf20 fr_ign_RAF20.tif --worldcover-provider --out replay-window
```

Run the second command in the environment with this package installed
(`python -m pip install -e .` from the repository root).

```text
python reproduction/replay_french_window.py replay-window
```

Expected output is 15,625 common cells, 28 shared cells in the pair, and 110
changed cells in the jointly written raster. The run writes
`preparation.json`, `replayed.npz` and `replay-scores.json`, and checks the
reference-event scores against the fixture within 0.001 m. The example
demonstrates raw-input alignment, frozen-action writeback and independent
scoring. It covers one fixed pair and six reference profiles within the same
window. The independent profiles were scored on the same grid and may fall
outside the edited footprint. Provider licenses govern all input rasters.

The [constraint-ablation trial ledger](constraint-ablation-trials.csv)
records four variants of the constraint model across the same
148 signed chain trials as Table 5. Each row includes target realization,
flank drift, and whether the candidate passed the common writeback checks.
The geometric check evaluates every trial before any fallback, including
those that satisfy the reduced linear system.
