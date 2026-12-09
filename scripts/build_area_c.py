"""Build Region II (Fort Ross & Bodega Head, 2 m, 128x128 tiles) from raw USGS DS 781 archives.

Requires GDAL/OGR Python bindings (`osgeo.gdal`, `osgeo.ogr`, `osgeo.osr`), NumPy, and Pillow.

Example:
    python scripts/build_area_c.py --raw-dir data/raw --output data/region2
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from osgeo import gdal, ogr, osr
from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
TILE = 128
IGNORE = 255
RES = 2.0

RAW_UNITS = [
    "Qmsl",  # 0: Marine shelf landslide deposits
    "Qmsd",  # 1: Shelf scour deposits (coarse/gravel)
    "Qmsc",  # 2: Coarse nearshore and shelf deposits
    "Qms",   # 3: Holocene shelf sand
    "Qmsf",  # 4: Fine-grained shelf deposits (clay/silt)
    "Kg",    # 5: Cretaceous granitic bedrock
    "Kfs",   # 6: Franciscan Complex bedrock
    "TKfs",  # 7: Tertiary-Cretaceous Franciscan bedrock
    "Tgr",   # 8: German Rancho Formation bedrock
    "Tsm",   # 9: Tertiary sedimentary bedrock
    "fsr",   # 10: Seafloor rock outcrop
    "gs",    # 11: Granitic seafloor outcrop
]
RAW_TO_TARGET = {
    "Qmsl": 0,  # Landslide
    "Qmsd": 1, "Qmsc": 1,  # Gravel
    "Qms": 2,   # Sand
    "Qmsf": 3,  # Clay
    "Kg": 4, "Kfs": 4, "TKfs": 4, "Tgr": 4, "Tsm": 4, "fsr": 4, "gs": 4,  # Bedrock
}
CLASSES = [
    {"id": 0, "source_value": "Qmsl", "name": "Landslide"},
    {"id": 1, "source_value": "Qmsd + Qmsc", "name": "Gravel"},
    {"id": 2, "source_value": "Qms", "name": "Sand"},
    {"id": 3, "source_value": "Qmsf", "name": "Clay"},
    {"id": 4, "source_value": "Kg + Kfs + TKfs + Tgr + Tsm + fsr + gs", "name": "Bedrock"},
]


def zip_member(path, suffix):
    with ZipFile(path) as archive:
        candidates = [name for name in archive.namelist() if name.lower().endswith(suffix)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {suffix} in {path}, got {candidates}")
    return f"/vsizip/{path.resolve()}/{candidates[0]}"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def footprint_bounds(valid, transform, ref):
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    lonlat = osr.SpatialReference()
    lonlat.ImportFromEPSG(4326)
    lonlat.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_lonlat = osr.CoordinateTransformation(ref, lonlat)
    corners = [
        to_lonlat.TransformPoint(*gdal.ApplyGeoTransform(transform, int(col), int(row)))
        for col in (cols.min(), cols.max() + 1)
        for row in (rows.min(), rows.max() + 1)
    ]
    return [
        min(p[0] for p in corners), min(p[1] for p in corners),
        max(p[0] for p in corners), max(p[1] for p in corners),
    ]


def save_preview(images, masks, output):
    palette = np.full((256, 3), 255, dtype=np.uint8)
    palette[:5] = [
        (194, 219, 242), (104, 145, 191), (230, 207, 239), (154, 117, 181), (143, 176, 72),
    ]
    pixels = Image.fromarray(images)
    nearest = getattr(Image, "Resampling", Image).NEAREST
    pixels.thumbnail((700, 850), nearest)
    classes = Image.fromarray(masks).resize(pixels.size, nearest)
    colors = Image.fromarray(palette[np.asarray(classes)])
    preview = Image.new("RGB", (2 * pixels.width + 10, pixels.height), "#eeeae4")
    preview.paste(pixels, (0, 0))
    preview.paste(colors, (pixels.width + 10, 0))
    preview.save(output)


def build_area_c(raw_dir: Path, output: Path, seed: int = 42):
    rasters = [
        raw_dir / "fort_ross/BackscatterA_8101_OffshoreFortRoss.zip",
        raw_dir / "fort_ross/BackscatterB_7125_OffshoreFortRoss.zip",
        raw_dir / "fort_ross/BackscatterC_Swath_OffshoreFortRoss.zip",
        raw_dir / "bodega_head/BackscatterA_8101_OffshoreBodegaHead.zip",
        raw_dir / "bodega_head/BackscatterB_7125_OffshoreBodegaHead.zip",
        raw_dir / "bodega_head/BackscatterC_Swath_OffshoreBodegaHead.zip",
    ]
    polygons = [
        (raw_dir / "fort_ross/Geology_OffshoreFortRoss.zip", "MapUnitAbb"),
        (raw_dir / "bodega_head/Geology_OffshoreBodegaHead.zip", "Type"),
    ]

    xmin, ymin, xmax, ymax = float("inf"), float("inf"), float("-inf"), float("-inf")
    ref_wkt = None
    for path in rasters:
        ds = gdal.Open(zip_member(path, ".tif"))
        gt = ds.GetGeoTransform()
        if gt[1:3] != (RES, 0) or gt[4:] != (0, -RES):
            raise ValueError(f"Unexpected transform in {path}: {gt}")
        if ref_wkt is None:
            ref_wkt = ds.GetProjection()
        x0, y1 = gt[0], gt[3]
        x1 = x0 + ds.RasterXSize * RES
        y0 = y1 - ds.RasterYSize * RES
        xmin, ymin = min(xmin, x0), min(ymin, y0)
        xmax, ymax = max(xmax, x1), max(ymax, y1)

    width = int(round((xmax - xmin) / RES))
    height = int(round((ymax - ymin) / RES))
    transform = (xmin, RES, 0.0, ymax, 0.0, -RES)
    print(f"Unified 2m grid: {height} x {width} ({height*width/1e6:.1f}M px)", flush=True)

    canvas = np.full((height, width), 255, dtype=np.uint8)
    valid_image = np.zeros((height, width), dtype=bool)
    for path in reversed(rasters):
        ds = gdal.Open(zip_member(path, ".tif"))
        gt = ds.GetGeoTransform()
        col0 = int(round((gt[0] - xmin) / RES))
        row0 = int(round((ymax - gt[3]) / RES))
        band = ds.GetRasterBand(1)
        nodata = band.GetNoDataValue()
        arr = band.ReadAsArray()
        mask = np.isfinite(arr)
        if nodata is not None:
            mask &= arr != nodata
        mask &= (arr >= 0) & (arr <= 254)
        sub = canvas[row0 : row0 + arr.shape[0], col0 : col0 + arr.shape[1]]
        sub_valid = valid_image[row0 : row0 + arr.shape[0], col0 : col0 + arr.shape[1]]
        sub[mask] = arr[mask].astype(np.uint8)
        sub_valid[mask] = True

    raw_mask_ds = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    raw_mask_ds.SetGeoTransform(transform)
    raw_mask_ds.SetProjection(ref_wkt)
    raw_mask_ds.GetRasterBand(1).Fill(IGNORE)

    for poly_path, field in polygons:
        member = zip_member(poly_path, ".shp")
        vds = ogr.Open(member)
        lyr = vds.GetLayer()
        for raw_id, code in enumerate(RAW_UNITS):
            lyr.SetAttributeFilter(f"\"{field}\" = '{code}'")
            if lyr.GetFeatureCount():
                gdal.RasterizeLayer(raw_mask_ds, [1], lyr, burn_values=[raw_id])

    source_masks = raw_mask_ds.ReadAsArray()
    lookup = np.full(256, IGNORE, dtype=np.uint8)
    for raw_id, code in enumerate(RAW_UNITS):
        lookup[raw_id] = RAW_TO_TARGET[code]
    masks = lookup[source_masks]
    source_labels_area = int(np.count_nonzero(masks != IGNORE)) * RES**2 / 1e6
    masks[~valid_image] = IGNORE

    th, tw = height // TILE, width // TILE
    valid_grid = (masks[: th * TILE, : tw * TILE] != IGNORE).reshape(th, TILE, tw, TILE)
    counts = valid_grid.sum(axis=(1, 3))
    origins = np.argwhere(counts == TILE * TILE) * TILE
    partial_count = int(np.count_nonzero((counts > 0) & (counts < TILE * TILE)))
    count = len(origins)
    if count == 0:
        raise ValueError("No fully valid 128x128 tiles found")

    train_count = round(0.8 * count)
    order = np.random.default_rng(seed).permutation(count)
    split = np.full(count, "test", dtype="<U5")
    split[order[:train_count]] = "train"
    label_rank = np.full(count, -1, dtype=np.int32)
    label_rank[order[:train_count]] = np.arange(train_count)

    tiles = np.empty((count, TILE, TILE), dtype=np.uint8)
    labels = np.empty((count, TILE, TILE), dtype=np.uint8)
    raw_tiles = np.empty((count, TILE, TILE), dtype=np.uint8)
    rows = []
    for index, (row, col) in enumerate(origins):
        row, col = int(row), int(col)
        tiles[index] = canvas[row : row + TILE, col : col + TILE]
        labels[index] = masks[row : row + TILE, col : col + TILE]
        raw_tiles[index] = source_masks[row : row + TILE, col : col + TILE]
        west, north = gdal.ApplyGeoTransform(transform, col, row)
        rows.append((index, row, col, west, north, split[index], int(label_rank[index])))

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "tiles.npz", backscatter=tiles, target=labels, usgs_geology=raw_tiles)
    with (output / "tiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "row", "col", "west_m", "north_m", "split", "label_rank"))
        writer.writerows(rows)

    preview_image = np.where(valid_image, canvas, 255).astype(np.uint8)
    save_preview(preview_image, masks, output / "overview.png")

    ref = osr.SpatialReference()
    ref.ImportFromWkt(ref_wkt)
    stats = {
        "dataset": "RegionII_FortRoss_BodegaHead",
        "source": "USGS DS 781 OffshoreFortRoss + OffshoreBodegaHead (Northern California Shelf)",
        "label_field": "MapUnitAbb (FortRoss) / Type (BodegaHead)",
        "classes": CLASSES,
        "usgs_geology_by_id": RAW_UNITS,
        "resolution_m": RES,
        "crs_wkt": ref_wkt,
        "grid_transform": transform,
        "grid_shape": [height, width],
        "footprint_lonlat_outer_bbox": footprint_bounds(valid_image, transform, ref),
        "image_area_km2": int(valid_image.sum()) * RES**2 / 1e6,
        "label_area_on_grid_km2": source_labels_area,
        "label_and_image_area_km2": int(np.count_nonzero(masks != IGNORE)) * RES**2 / 1e6,
        "tile_size": TILE,
        "full_tile_count": count,
        "partial_tile_count": partial_count,
        "split_seed": seed,
        "splits": {},
        "input_sha256": {p.name: sha256(p) for p in rasters + [p for p, _ in polygons]},
    }
    for subset in ("train", "test"):
        px = labels[split == subset]
        freq = np.bincount(px.ravel(), minlength=len(CLASSES))
        stats["splits"][subset] = {
            "tiles": int(len(px)),
            "percent_by_id": (100 * freq / freq.sum()).round(3).tolist(),
        }
    (output / "metadata.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"Built {output}: {count} tiles (train={train_count}, test={count - train_count})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build Region II (Fort Ross & Bodega Head) 2-m 128x128 tile dataset")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "region2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    gdal.UseExceptions()
    ogr.UseExceptions()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".build-r2-") as staging:
        staged = Path(staging) / "region2"
        build_area_c(args.raw_dir, staged, args.seed)
        staged.rename(args.output)


if __name__ == "__main__":
    main()
