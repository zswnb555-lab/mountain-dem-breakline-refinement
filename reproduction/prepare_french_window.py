"""Align one archived French example from provider rasters with GDAL."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from osgeo import gdal

FIXTURE = Path(__file__).with_name("french-window.json")

def fingerprint(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()

def open_raster(path):
    source = gdal.Open(str(path))
    if source is None:
        raise ValueError(f"Cannot open {path}")
    return source

def aligned(source, bounds, cell, method, kind=gdal.GDT_Float32, nodata=-9999):
    tile = gdal.Warp("", source, format="MEM", dstSRS="EPSG:2154", outputBounds=bounds,
                     xRes=cell, yRes=cell, outputType=kind, resampleAlg=method,
                     dstNodata=nodata, warpOptions=["APPLY_VERTICAL_SHIFT=NO"])
    out = tile.ReadAsArray()
    expected_shape = (1000 // cell, 1000 // cell)
    if out.shape != expected_shape or not np.isfinite(out).all() or np.any(out == nodata):
        raise ValueError(f"Incomplete aligned raster {source.GetDescription()}")
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("ortho", "lidar", "glo", "fab", "egm2008", "raf20"):
        parser.add_argument(f"--{label}", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worldcover", type=Path, help="Local ESA WorldCover 2021 v200 source tile.")
    group.add_argument("--worldcover-provider", action="store_true",
                       help="Read the exact WorldCover source by range request.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gdal.UseExceptions()
    gdal.SetCacheMax(24 * 1024**2)
    gdal.SetConfigOption("GDAL_HTTP_CONNECTTIMEOUT", "8")
    gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", "15")
    gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    spec = json.loads(FIXTURE.read_text(encoding="utf8"))
    source_hashes = {}
    for label, info in spec["sources"].items():
        path = getattr(args, label, None)
        if path is None or "sha256" not in info:
            continue
        source_hashes[label] = fingerprint(path)
        if source_hashes[label] != info["sha256"]:
            raise ValueError(f"{label} differs from the archived source: {source_hashes[label]}")

    bounds = spec["bounds"]
    dtm = open_raster(args.lidar)
    terrain = dtm.ReadAsArray()
    rgb = open_raster(args.ortho).ReadAsArray()
    expected_transform = (bounds[0], 1, 0, bounds[3], 0, -1)
    np.testing.assert_allclose(dtm.GetGeoTransform(), expected_transform, rtol=0, atol=1e-7)
    if terrain.shape != (1000, 1000) or rgb.shape != (3, 2000, 2000):
        raise ValueError("Expected the archived 1 m LiDAR DTM and 0.5 m orthophoto")
    good = (dtm.GetRasterBand(1).GetMaskBand().ReadAsArray() > 0) & (terrain > 0) & (terrain < 5000)
    valid10 = good.reshape(100, 10, 100, 10).all((1, 3))
    valid10 &= (rgb > 0).any(axis=0).reshape(100, 20, 100, 20).mean((1, 3)) >= .99
    if args.worldcover:
        worldcover = aligned(open_raster(args.worldcover), bounds, 10, "near", gdal.GDT_Byte, 0)
    else:
        url = spec["sources"]["worldcover"]["url"]
        alternatives = (url, url.replace("s3.eu-central-1", "s3"),
                        url.replace("esa-worldcover.s3.eu-central-1", "s3.eu-central-1")
                           .replace(".amazonaws.com/v200", ".amazonaws.com/esa-worldcover/v200"))
        for i, link in enumerate(alternatives):
            try:
                worldcover = aligned(open_raster("/vsicurl/" + link), bounds, 10, "near", gdal.GDT_Byte, 0)
                break
            except RuntimeError:
                gdal.VSICurlClearCache()
                if i == len(alternatives) - 1:
                    raise
    cover_sha256 = sha256(worldcover.tobytes()).hexdigest()
    if cover_sha256 != spec.get('expected_worldcover_crop_sha256', cover_sha256):
        raise ValueError('Aligned WorldCover classes differ from the frozen crop')
    valid10 &= worldcover != 80
    vertical = (aligned(open_raster(args.egm2008), bounds, 8, "bilinear")
                - aligned(open_raster(args.raf20), bounds, 8, "bilinear"))
    glo = aligned(open_raster(args.glo), bounds, 8, "cubic") + vertical
    fab = aligned(open_raster(args.fab), bounds, 8, "bilinear") + vertical
    image8 = rgb.reshape(3, 125, 16, 125, 16).mean((2, 4), dtype=np.float32).transpose(1, 2, 0) / 255
    reference = terrain.reshape(125, 8, 125, 8).mean((1, 3), dtype=np.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "predictors.npz", glo_cubic=glo, fab_bilinear=fab,
                        rgb=image8, cover_valid10=valid10)
    np.savez_compressed(args.out / "reference.npz", reference=reference)
    provenance = dict(window=spec["tile"], raw_sha256=source_hashes, gdal=gdal.VersionInfo(),
                      worldcover_crop_sha256=cover_sha256,
                      valid_land_10m=int(valid10.sum()), vertical_shift_range_m=[
                          float(vertical.min()), float(vertical.max())])
    (args.out / "preparation.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")
    print(provenance, flush=True)

if __name__ == "__main__":
    main()
