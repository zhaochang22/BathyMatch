"""Build Region I (Morro Bay & Point Buchon, 2 m, 128x128 tiles) from raw USGS DS 781 archives.

Requires GDAL/OGR Python bindings (`osgeo.gdal`, `osgeo.ogr`, `osgeo.osr`), NumPy, and Pillow.

Example:
    python scripts/build_dataset.py A data/region1 --raw-dir data/raw
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from osgeo import gdal, ogr, osr
from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
TILE = 128
IGNORE = 255
AREA_A = {
    "Qms": "Holocene shelf sand",
    "Qmsd": "Shelf scour deposits",
    "Qmsc": "Coarse nearshore and shelf deposits",
    "Qmsf": "Fine-grained shelf deposits",
    "Tbu": "Sedimentary bedrock",
    "Qmp": "Marine pockmarks",
    "Qas": "Asphalt deposits",
}
AREA_A_PAPER = {
    "Tbu / Neogene sedimentary bedrock": "Sediment",
    "Qmsd + Qmsc": "Gravel",
    "Qms": "Sand",
    "Qmsf": "Clay",
    "Tbu / Late Tertiary sedimentary bedrock": "Bedrock",
}
AREA_B = {
    "S1.2.2.5": "Mud",
    "S1.2.2.3": "Muddy sand",
    "S1.2.2.2": "Sand",
    "S1.2.1": "Coarse unconsolidated",
    "S1.1": "Rock (USGS: Bedrock)",
    "S1.2.2": "Fine unconsolidated",
}


def zip_member(path, suffix):
    with ZipFile(path) as archive:
        candidates = [name for name in archive.namelist() if name.lower().endswith(suffix)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {suffix} in {path}, got {candidates}")
    return f"/vsizip/{path.resolve()}/{candidates[0]}"


def mask_on_grid(source_paths, field, categories, grid):
    mask = gdal.GetDriverByName("MEM").Create(
        "", grid.RasterXSize, grid.RasterYSize, 1, gdal.GDT_Byte
    )
    mask.SetGeoTransform(grid.GetGeoTransform())
    mask.SetProjection(grid.GetProjection())
    mask.GetRasterBand(1).Fill(IGNORE)
    seen = set()
    for path in source_paths:
        member = zip_member(path, ".shp")
        datasource = ogr.Open(member)
        layer = datasource.GetLayer()
        if not layer.GetSpatialRef().IsSame(grid.GetSpatialRef()):
            datasource = gdal.VectorTranslate(
                "", member, format="Memory", dstSRS=grid.GetProjection(), selectFields=[field]
            )
            layer = datasource.GetLayer()
        if layer.FindFieldIndex(field, True) < 0:
            raise ValueError(f"Missing {field} in {path}")
        layer.SetIgnoredFields(["OGR_GEOMETRY"])
        values = defaultdict(set)
        for feature in layer:
            raw = str(feature[field])
            values[raw.strip().lower()].add(raw)
        seen.update(values)
        layer.SetIgnoredFields([])
        for category_id, key in enumerate(categories):
            literals = values.get(key.lower())
            if literals:
                quoted = ", ".join("'" + value.replace("'", "''") + "'" for value in sorted(literals))
                layer.SetAttributeFilter(f'"{field}" IN ({quoted})')
                gdal.RasterizeLayer(mask, [1], layer, burn_values=[category_id])
        if field == "Geology":
            layer.SetAttributeFilter(
                "Geology = 'Tbu' AND GeolgyDesc = 'Neogene sedimentary bedrock'"
            )
            if layer.GetFeatureCount():
                gdal.RasterizeLayer(mask, [1], layer, burn_values=[len(AREA_A)])
    if seen != {key.lower() for key in categories}:
        raise ValueError(f"Input classes changed in {field}: {sorted(seen)}")
    return mask.ReadAsArray()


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
    palette[:7] = [
        (194, 219, 242), (104, 145, 191), (230, 207, 239), (154, 117, 181),
        (143, 176, 72), (235, 194, 161), (167, 121, 102),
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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def tile_origins(grid, rasters, phases, masks):
    transform = grid.GetGeoTransform()
    blocks = []
    for path, (phase_row, phase_col) in zip(rasters, phases):
        source = gdal.Open(zip_member(path, ".tif"))
        source_transform = source.GetGeoTransform()
        col, row = gdal.ApplyGeoTransform(
            gdal.InvGeoTransform(transform), source_transform[0], source_transform[3]
        )
        if max(abs(row - round(row)), abs(col - round(col))) > 1e-6:
            raise ValueError(f"Pixel grids do not align: {path}")
        row, col = round(row) + phase_row, round(col) + phase_col
        height = (source.RasterYSize - phase_row) // TILE
        width = (source.RasterXSize - phase_col) // TILE
        label_tiles = masks[row : row + height * TILE, col : col + width * TILE].reshape(
            height, TILE, width, TILE
        )
        valid = label_tiles != IGNORE
        if len(rasters) > 1:
            band = source.GetRasterBand(1)
            values = band.ReadAsArray(phase_col, phase_row, width * TILE, height * TILE)
            valid &= (values != band.GetNoDataValue()).reshape(height, TILE, width, TILE)
        counts = valid.sum(axis=(1, 3))
        origins = np.argwhere(counts == TILE * TILE) * TILE + [row, col]
        partial = int(np.count_nonzero((counts > 0) & (counts < TILE * TILE)))
        blocks.append((origins, partial))
    return np.concatenate([origins for origins, _ in blocks]), sum(partial for _, partial in blocks)


def build(name, rasters, phases, polygons, field, categories, resolution, output, seed, background=None):
    grid = gdal.BuildVRT("", [zip_member(path, ".tif") for path in rasters])
    if grid is None or len(grid.GetFileList()) != len(rasters):
        raise ValueError(f"Could not mosaic all backscatter inputs for {name}")
    transform = grid.GetGeoTransform()
    if transform[1:3] != (resolution, 0) or transform[4:] != (0, -resolution):
        raise ValueError(f"Unexpected grid transform for {name}: {transform}")
    ref = grid.GetSpatialRef()
    images = grid.ReadAsArray()
    nodata = grid.GetRasterBand(1).GetNoDataValue()
    if nodata is None or images.ndim != 2:
        raise ValueError(f"Expected one band with declared NoData for {name}")
    valid_image = np.isfinite(images) & (images != nodata)
    masks = mask_on_grid(polygons, field, categories, grid)
    source_labels_area = int(np.count_nonzero(masks != IGNORE)) * resolution**2 / 1e6
    source_masks = None
    if field == "Geology":
        source_masks = masks
        lookup = np.full(256, IGNORE, dtype=np.uint8)
        lookup[:8] = [2, 1, 1, 3, 4, IGNORE, IGNORE, 0]
        masks = lookup[source_masks]
        categories = AREA_A_PAPER
    background_in_labels = None
    if background is not None:
        background_in_labels = int(np.count_nonzero((images == background) & (masks != IGNORE)))
        valid_image &= images != background
    masks[~valid_image] = IGNORE
    output.mkdir()

    indices, partial_count = tile_origins(grid, rasters, phases, masks)
    if not len(indices):
        raise ValueError(f"No fully valid tiles in {name}")
    count = len(indices)
    train_count = round(0.8 * count)
    order = np.random.default_rng(seed).permutation(count)
    split = np.full(count, "test", dtype="<U5")
    split[order[:train_count]] = "train"
    label_rank = np.full(count, -1, dtype=np.int32)
    label_rank[order[:train_count]] = np.arange(train_count)
    tiles = np.empty((count, TILE, TILE), dtype=images.dtype)
    labels = np.empty((count, TILE, TILE), dtype=np.uint8)
    rows = []
    for index, (row, col) in enumerate(indices):
        row, col = int(row), int(col)
        tiles[index] = images[row : row + TILE, col : col + TILE]
        labels[index] = masks[row : row + TILE, col : col + TILE]
        west, north = gdal.ApplyGeoTransform(transform, col, row)
        rows.append((index, row, col, west, north, split[index], label_rank[index]))

    arrays = {"backscatter": tiles, "target": labels}
    if source_masks is not None:
        arrays["usgs_geology"] = np.stack([
            source_masks[row : row + TILE, col : col + TILE] for row, col in indices
        ])
    np.savez_compressed(output / "tiles.npz", **arrays)
    with (output / "tiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "row", "col", "west_m", "north_m", "split", "label_rank"))
        writer.writerows(rows)
    preview_image = np.where(valid_image, images, 255).clip(0, 255).astype(np.uint8)
    save_preview(preview_image, masks, output / "overview.png")
    stats = {
        "dataset": name,
        "label_field": field,
        "classes": [
            {"id": index, "source_value": key, "name": value}
            for index, (key, value) in enumerate(categories.items())
        ],
        "resolution_m": resolution,
        "crs_wkt": grid.GetProjection(),
        "grid_transform": transform,
        "grid_shape": images.shape,
        "footprint_lonlat_outer_bbox": footprint_bounds(valid_image, transform, ref),
        "image_area_km2": int(valid_image.sum()) * resolution**2 / 1e6,
        "label_area_on_grid_km2": source_labels_area,
        "label_and_image_area_km2": int(np.count_nonzero(masks != IGNORE)) * resolution**2 / 1e6,
        "declared_image_nodata": nodata,
        "additional_excluded_background": background,
        "background_pixels_inside_source_labels": background_in_labels,
        "tile_size": TILE,
        "full_tile_count": count,
        "partial_tile_count": partial_count,
        "tile_phase_row_col_by_raster": {path.name: phase for path, phase in zip(rasters, phases)},
        "split_seed": seed,
        "splits": {},
        "input_sha256": {path.name: sha256(path) for path in rasters + polygons},
    }
    for subset in ("train", "test"):
        pixels = labels[split == subset]
        frequencies = np.bincount(pixels.ravel(), minlength=len(categories))
        stats["splits"][subset] = {
            "tiles": len(pixels),
            "percent_by_id": (100 * frequencies / frequencies.sum()).round(3).tolist(),
        }
    if source_masks is not None:
        stats["usgs_geology_by_id"] = list(AREA_A) + ["Tbu / Neogene sedimentary bedrock"]
    (output / "metadata.json").write_text(json.dumps(stats, indent=2) + "\n")


def build_area(args, output):
    raw_dir = args.raw_dir
    if args.area == "A":
        sources = (("morro_bay", "OffshoreMorroBay"), ("point_buchon", "OffshorePointBuchon"))
        rasters = [raw_dir / folder / f"Backscatter_{name}.zip" for folder, name in sources]
        polygons = [raw_dir / folder / f"CMECS_{name}.zip" for folder, name in sources]
        build(
            "RegionI_MorroBay_PointBuchon",
            rasters,
            [(63, 54), (62, 59)],
            polygons,
            "Geology",
            AREA_A,
            2,
            output,
            args.seed,
        )
    else:
        source = raw_dir / "caldig_v2"
        build(
            "B_caldig_v2",
            [source / "Cal_DIG_I_v2_Backscatter.zip"],
            [(39, 33)],
            [source / "Cal_DIG_I_v2_CMECS.zip"],
            "Substrate",
            AREA_B,
            10,
            output,
            args.seed,
            background=0,
        )


def main():
    parser = argparse.ArgumentParser(description="Build Region I (Area A) 2-m 128x128 tile dataset from USGS DS 781 zips")
    parser.add_argument("area", choices=("A", "B"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data" / "raw")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    gdal.UseExceptions()
    ogr.UseExceptions()
    gdal.SetCacheMax(256 * 1024**2)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".build-") as staging:
        staged_output = Path(staging) / "dataset"
        build_area(args, staged_output)
        staged_output.rename(args.output)


if __name__ == "__main__":
    main()
