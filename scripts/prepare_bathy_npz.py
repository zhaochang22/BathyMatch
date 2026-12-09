"""Co-register 2-m USGS DS 781 bathymetry GeoTIFFs onto Region I or Region II tile grids and compute slope.

Produces the compressed NPZ (`bathymetry_m`, `slope_deg`, `bathymetry_valid`, `slope_valid`, `tile_ids`)
expected by `bathymatch.data.PrivilegedTileData`.

Requires GDAL/OGR Python bindings (`osgeo.gdal`, `osgeo.osr`) and NumPy.

Example:
    python scripts/prepare_bathy_npz.py \
        --data-dir data/region1 \
        --bathy-zips data/raw/morro_bay/Bathymetry_OffshoreMorroBay.zip \
                     data/raw/point_buchon/Bathymetry_OffshorePointBuchon.zip \
        --output data/region1/bathy_slope.npz
"""

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from osgeo import gdal, osr


def zip_tif_member(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        candidates = [name for name in archive.namelist() if name.lower().endswith(".tif")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one .tif in {path}, got {candidates}")
    return f"/vsizip/{path.resolve()}/{candidates[0]}"


def main():
    p = argparse.ArgumentParser(description="Co-register USGS 2-m bathymetry zips onto 128x128 backscatter tiles")
    p.add_argument("--data-dir", type=Path, required=True, help="Built dataset directory containing metadata.json and tiles.csv")
    p.add_argument("--bathy-zips", type=Path, nargs="+", required=True, help="One or more USGS Bathymetry_*.zip files")
    p.add_argument("--output", type=Path, required=True, help="Output path for bathy_slope.npz")
    args = p.parse_args()

    gdal.UseExceptions()
    metadata = json.loads((args.data_dir / "metadata.json").read_text())
    transform = tuple(metadata["grid_transform"])
    height, width = int(metadata["grid_shape"][0]), int(metadata["grid_shape"][1])
    res = float(metadata["resolution_m"])
    tile_size = int(metadata["tile_size"])
    dst_wkt = metadata["crs_wkt"]
    dst_crs = osr.SpatialReference(wkt=dst_wkt)

    elevation = np.full((height, width), np.nan, dtype=np.float32)
    xmin, dx, _, ymax, _, dy = transform
    xmax = xmin + width * dx
    ymin = ymax + height * dy

    for zpath in args.bathy_zips:
        member = zip_tif_member(zpath)
        ds = gdal.Open(member)
        src_tf = ds.GetGeoTransform()
        src_crs = osr.SpatialReference(wkt=ds.GetProjection())
        exact_aligned = (
            src_crs.IsSame(dst_crs)
            and abs(src_tf[1] - res) < 1e-6
            and abs(src_tf[5] + res) < 1e-6
            and abs((src_tf[0] - xmin) / res - round((src_tf[0] - xmin) / res)) < 1e-6
            and abs((ymax - src_tf[3]) / res - round((ymax - src_tf[3]) / res)) < 1e-6
        )
        if exact_aligned:
            col0 = int(round((src_tf[0] - xmin) / res))
            row0 = int(round((ymax - src_tf[3]) / res))
            arr = ds.ReadAsArray().astype(np.float32)
            nodata = ds.GetRasterBand(1).GetNoDataValue()
            valid = np.isfinite(arr)
            if nodata is not None:
                valid &= arr != nodata
            r_start, r_end = max(0, row0), min(height, row0 + arr.shape[0])
            c_start, c_end = max(0, col0), min(width, col0 + arr.shape[1])
            sub_arr = arr[r_start - row0 : r_end - row0, c_start - col0 : c_end - col0]
            sub_val = valid[r_start - row0 : r_end - row0, c_start - col0 : c_end - col0]
            dest = elevation[r_start:r_end, c_start:c_end]
            dest[sub_val] = sub_arr[sub_val]
            print(f"[exact-grid] {zpath.name}: {int(sub_val.sum()):,} valid pixels", flush=True)
        else:
            warped = gdal.Warp(
                "",
                ds,
                format="MEM",
                dstSRS=dst_wkt,
                outputBounds=(xmin, ymin, xmax, ymax),
                width=width,
                height=height,
                resampleAlg=gdal.GRA_Bilinear,
                dstNodata=-9999.0,
            )
            arr = warped.ReadAsArray().astype(np.float32)
            valid = np.isfinite(arr) & (arr != -9999.0)
            elevation[valid] = arr[valid]
            print(f"[warped] {zpath.name}: {int(valid.sum()):,} valid pixels", flush=True)

    # Positive-down depth in meters and central-difference seafloor slope (degrees, 4-m span)
    depth = -elevation
    grad_east = (elevation[1:-1, 2:] - elevation[1:-1, :-2]) / (2.0 * res)
    grad_north = (elevation[:-2, 1:-1] - elevation[2:, 1:-1]) / (2.0 * res)
    slope = np.full_like(elevation, np.nan)
    slope[1:-1, 1:-1] = np.degrees(np.arctan(np.hypot(grad_east, grad_north)))
    slope[~np.isfinite(elevation)] = np.nan
    del grad_east, grad_north, elevation

    with (args.data_dir / "tiles.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    n_tiles = len(rows)
    if [int(r["index"]) for r in rows] != list(range(n_tiles)):
        raise ValueError("tiles.csv indices must be contiguous 0..N-1")

    bathy_tiles = np.empty((n_tiles, tile_size, tile_size), dtype=np.float32)
    slope_tiles = np.empty((n_tiles, tile_size, tile_size), dtype=np.float32)
    for row in rows:
        idx, r0, c0 = int(row["index"]), int(row["row"]), int(row["col"])
        bathy_tiles[idx] = depth[r0 : r0 + tile_size, c0 : c0 + tile_size]
        slope_tiles[idx] = slope[r0 : r0 + tile_size, c0 : c0 + tile_size]

    depth_valid = np.isfinite(bathy_tiles)
    slope_valid = np.isfinite(slope_tiles)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        bathymetry_m=bathy_tiles,
        slope_deg=slope_tiles,
        bathymetry_valid=depth_valid,
        slope_valid=slope_valid,
        tile_ids=np.arange(n_tiles, dtype=np.int64),
        grid_transform=np.asarray(transform, dtype=np.float64),
        grid_shape=np.asarray([height, width], dtype=np.int64),
    )
    print(
        f"Saved {args.output}: {n_tiles} tiles | "
        f"depth_valid={depth_valid.mean():.4%} slope_valid={slope_valid.mean():.4%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
