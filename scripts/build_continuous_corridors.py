#!/usr/bin/env python3
"""Build continuous 2-m full-corridor rasters and run Hann-blended sliding-window BathyMatch inference.

Stage 1 (GDAL environment):     python scripts/build_continuous_corridors.py --stage extract --raw-dir data/raw --out-raw runs/continuous_corridors_raw.npz
Stage 2 (PyTorch environment):  python scripts/build_continuous_corridors.py --stage infer --out-raw runs/continuous_corridors_raw.npz --out-pred runs/continuous_whole_area_pred.npz --ckpt-region1 ... --ckpt-region2 ... --arch dinov2_s
"""

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


IGNORE = 255


def zip_member(path: Path, suffix: str) -> str:
    with ZipFile(path) as archive:
        candidates = [name for name in archive.namelist() if name.lower().endswith(suffix)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {suffix} in {path}, got {candidates}")
    return f"/vsizip/{path.resolve()}/{candidates[0]}"


def warp_bathy_to_grid(bathy_zips, width, height, transform, dst_wkt):
    from osgeo import gdal

    src_vrt = gdal.BuildVRT("", [zip_member(p, ".tif") for p in bathy_zips])
    xmin, dx, _, ymax, _, dy = transform
    xmax = xmin + width * dx
    ymin = ymax + height * dy
    warped = gdal.Warp(
        "",
        src_vrt,
        format="MEM",
        dstSRS=dst_wkt,
        outputBounds=(xmin, ymin, xmax, ymax),
        width=width,
        height=height,
        resampleAlg=gdal.GRA_Bilinear,
        dstNodata=-9999.0,
    )
    arr = warped.ReadAsArray().astype(np.float32)
    nodata = warped.GetRasterBand(1).GetNoDataValue()
    valid = np.isfinite(arr) & (arr > -500.0) & (arr < 50.0)
    if nodata is not None:
        valid &= arr != nodata
    return np.where(valid, -np.abs(arr), np.nan)


def crop_to_valid(bs, bathy, gt, transform, ref_wkt, pad=16):
    from osgeo import gdal, osr

    valid = (bs < 255) & (gt < 5)
    ys, xs = np.where(valid)
    height, width = bs.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(height, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(width, int(xs.max()) + pad + 1)

    ref = osr.SpatialReference()
    ref.ImportFromWkt(ref_wkt)
    lonlat = osr.SpatialReference()
    lonlat.ImportFromEPSG(4326)
    lonlat.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_ll = osr.CoordinateTransformation(ref, lonlat)
    corners = [
        to_ll.TransformPoint(*gdal.ApplyGeoTransform(transform, col, row))
        for col in (x0, x1)
        for row in (y0, y1)
    ]
    bbox = np.array(
        [
            min(p[0] for p in corners), min(p[1] for p in corners),
            max(p[0] for p in corners), max(p[1] for p in corners),
        ],
        dtype=np.float64,
    )
    return bs[y0:y1, x0:x1], bathy[y0:y1, x0:x1], gt[y0:y1, x0:x1], bbox


def extract_region_i(raw_dir: Path):
    from osgeo import gdal, ogr

    gdal.UseExceptions()
    ogr.UseExceptions()

    sources = (("morro_bay", "OffshoreMorroBay"), ("point_buchon", "OffshorePointBuchon"))
    bs_zips = [raw_dir / folder / f"Backscatter_{name}.zip" for folder, name in sources]
    ba_zips = [raw_dir / folder / f"Bathymetry_{name}.zip" for folder, name in sources]
    poly_zips = [raw_dir / folder / f"CMECS_{name}.zip" for folder, name in sources]

    grid = gdal.BuildVRT("", [zip_member(p, ".tif") for p in bs_zips])
    transform = grid.GetGeoTransform()
    ref_wkt = grid.GetProjection()
    width, height = grid.RasterXSize, grid.RasterYSize

    bs_raw = grid.ReadAsArray()
    nodata = grid.GetRasterBand(1).GetNoDataValue()
    valid_bs = np.isfinite(bs_raw) & (bs_raw != nodata) & (bs_raw >= 0) & (bs_raw <= 254)
    bs = np.where(valid_bs, bs_raw.astype(np.uint8), 255)

    area_a_keys = ["Qms", "Qmsd", "Qmsc", "Qmsf", "Tbu", "Qmp", "Qas"]
    mask_ds = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    mask_ds.SetGeoTransform(transform)
    mask_ds.SetProjection(ref_wkt)
    mask_ds.GetRasterBand(1).Fill(IGNORE)

    for p in poly_zips:
        member = zip_member(p, ".shp")
        vds = ogr.Open(member)
        lyr = vds.GetLayer()
        if not lyr.GetSpatialRef().IsSame(grid.GetSpatialRef()):
            vds = gdal.VectorTranslate(
                "", member, format="Memory", dstSRS=ref_wkt, selectFields=["Geology", "GeolgyDesc"]
            )
            lyr = vds.GetLayer()
        lyr.SetIgnoredFields(["OGR_GEOMETRY"])
        values = defaultdict(set)
        for feat in lyr:
            raw = str(feat["Geology"])
            values[raw.strip().lower()].add(raw)
        lyr.SetIgnoredFields([])
        for cid, key in enumerate(area_a_keys):
            lits = values.get(key.lower())
            if lits:
                quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in sorted(lits))
                lyr.SetAttributeFilter(f'"Geology" IN ({quoted})')
                gdal.RasterizeLayer(mask_ds, [1], lyr, burn_values=[cid])
        lyr.SetAttributeFilter("Geology = 'Tbu' AND GeolgyDesc = 'Neogene sedimentary bedrock'")
        if lyr.GetFeatureCount():
            gdal.RasterizeLayer(mask_ds, [1], lyr, burn_values=[len(area_a_keys)])

    raw_gt = mask_ds.ReadAsArray()
    lookup = np.full(256, IGNORE, dtype=np.uint8)
    lookup[:8] = [2, 1, 1, 3, 4, IGNORE, IGNORE, 0]
    gt = lookup[raw_gt]
    gt[~valid_bs] = IGNORE

    bathy = warp_bathy_to_grid(ba_zips, width, height, transform, ref_wkt)
    bathy[~valid_bs] = np.nan

    bs_c, ba_c, gt_c, bbox = crop_to_valid(bs, bathy, gt, transform, ref_wkt, pad=16)
    print(f"Region I continuous 2m: shape={bs_c.shape}, valid={(gt_c < 5).sum()/1e6:.2f}M px, bbox={bbox.round(4)}")
    return bs_c, ba_c, gt_c, bbox


def extract_region_ii(raw_dir: Path):
    from osgeo import gdal, ogr

    gdal.UseExceptions()
    ogr.UseExceptions()

    res = 2.0
    rasters = [
        raw_dir / "fort_ross/BackscatterA_8101_OffshoreFortRoss.zip",
        raw_dir / "fort_ross/BackscatterB_7125_OffshoreFortRoss.zip",
        raw_dir / "fort_ross/BackscatterC_Swath_OffshoreFortRoss.zip",
        raw_dir / "bodega_head/BackscatterA_8101_OffshoreBodegaHead.zip",
        raw_dir / "bodega_head/BackscatterB_7125_OffshoreBodegaHead.zip",
        raw_dir / "bodega_head/BackscatterC_Swath_OffshoreBodegaHead.zip",
    ]
    ba_zips = [
        raw_dir / "fort_ross/Bathymetry_OffshoreFortRoss.zip",
        raw_dir / "bodega_head/Bathymetry_OffshoreBodegaHead.zip",
    ]
    polygons = [
        (raw_dir / "fort_ross/Geology_OffshoreFortRoss.zip", "MapUnitAbb"),
        (raw_dir / "bodega_head/Geology_OffshoreBodegaHead.zip", "Type"),
    ]
    raw_units = ["Qmsl", "Qmsd", "Qmsc", "Qms", "Qmsf", "Kg", "Kfs", "TKfs", "Tgr", "Tsm", "fsr", "gs"]
    raw_to_target = {
        "Qmsl": 0, "Qmsd": 1, "Qmsc": 1, "Qms": 2, "Qmsf": 3,
        "Kg": 4, "Kfs": 4, "TKfs": 4, "Tgr": 4, "Tsm": 4, "fsr": 4, "gs": 4,
    }

    xmin, ymin, xmax, ymax = float("inf"), float("inf"), float("-inf"), float("-inf")
    ref_wkt = None
    for path in rasters:
        ds = gdal.Open(zip_member(path, ".tif"))
        gt_t = ds.GetGeoTransform()
        if ref_wkt is None:
            ref_wkt = ds.GetProjection()
        x0, y1 = gt_t[0], gt_t[3]
        xmin, ymin = min(xmin, x0), min(ymin, y1 - ds.RasterYSize * res)
        xmax, ymax = max(xmax, x0 + ds.RasterXSize * res), max(ymax, y1)

    width = int(round((xmax - xmin) / res))
    height = int(round((ymax - ymin) / res))
    transform = (xmin, res, 0.0, ymax, 0.0, -res)

    bs = np.full((height, width), 255, dtype=np.uint8)
    valid_bs = np.zeros((height, width), dtype=bool)
    for path in reversed(rasters):
        ds = gdal.Open(zip_member(path, ".tif"))
        gt_t = ds.GetGeoTransform()
        col0 = int(round((gt_t[0] - xmin) / res))
        row0 = int(round((ymax - gt_t[3]) / res))
        band = ds.GetRasterBand(1)
        nodata = band.GetNoDataValue()
        arr = band.ReadAsArray()
        m = np.isfinite(arr) & (arr >= 0) & (arr <= 254)
        if nodata is not None:
            m &= arr != nodata
        sub = bs[row0 : row0 + arr.shape[0], col0 : col0 + arr.shape[1]]
        sub_v = valid_bs[row0 : row0 + arr.shape[0], col0 : col0 + arr.shape[1]]
        sub[m] = arr[m].astype(np.uint8)
        sub_v[m] = True

    mask_ds = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    mask_ds.SetGeoTransform(transform)
    mask_ds.SetProjection(ref_wkt)
    mask_ds.GetRasterBand(1).Fill(IGNORE)
    for poly_path, field in polygons:
        vds = ogr.Open(zip_member(poly_path, ".shp"))
        lyr = vds.GetLayer()
        for raw_id, code in enumerate(raw_units):
            lyr.SetAttributeFilter(f'"{field}" = \'{code}\'')
            if lyr.GetFeatureCount():
                gdal.RasterizeLayer(mask_ds, [1], lyr, burn_values=[raw_id])

    raw_gt = mask_ds.ReadAsArray()
    lookup = np.full(256, IGNORE, dtype=np.uint8)
    for raw_id, code in enumerate(raw_units):
        lookup[raw_id] = raw_to_target[code]
    gt = lookup[raw_gt]
    gt[~valid_bs] = IGNORE

    bathy = warp_bathy_to_grid(ba_zips, width, height, transform, ref_wkt)
    bathy[~valid_bs] = np.nan

    bs_c, ba_c, gt_c, bbox = crop_to_valid(bs, bathy, gt, transform, ref_wkt, pad=16)
    print(f"Region II continuous 2m: shape={bs_c.shape}, valid={(gt_c < 5).sum()/1e6:.2f}M px, bbox={bbox.round(4)}")
    return bs_c, ba_c, gt_c, bbox


def sliding_infer_continuous(
    bs_2m: np.ndarray,
    gt_2m: np.ndarray,
    ckpt_path: Path,
    arch: str,
    tile: int = 128,
    stride: int = 64,
    ds_out: int = 2,
    batch_size: int = 96,
):
    """Seamless overlapping Hann-blended sliding-window inference over the continuous 2-m corridor."""
    import torch
    from bathymatch.models import build_backbone_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_backbone_model(arch, classes=5, weights=None)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    height, width = bs_2m.shape
    valid_bs = bs_2m < 255
    valid_gt = gt_2m < 5

    pad_h = (stride - (height - tile) % stride) % stride if height > tile else (tile - height)
    pad_w = (stride - (width - tile) % stride) % stride if width > tile else (tile - width)
    hp, wp = height + pad_h, width + pad_w

    med_val = int(np.median(bs_2m[valid_bs]))
    bs_pad = np.full((hp, wp), med_val, dtype=np.uint8)
    bs_pad[:height, :width] = np.where(valid_bs, bs_2m, med_val)

    valid_pad = np.zeros((hp, wp), dtype=bool)
    valid_pad[:height, :width] = valid_gt

    coords = [
        (r, c)
        for r in range(0, hp - tile + 1, stride)
        for c in range(0, wp - tile + 1, stride)
        if valid_pad[r : r + tile, c : c + tile].any()
    ]

    w1d = np.hanning(tile + 2)[1:-1].astype(np.float32)
    w2d = np.outer(w1d, w1d) + 0.05

    prob_acc = np.zeros((5, hp, wp), dtype=np.float32)
    w_acc = np.zeros((hp, wp), dtype=np.float32)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print(f"Inferring {len(coords)} overlapping windows ({arch}) on {device}...", flush=True)
    with torch.inference_mode():
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i : i + batch_size]
            patches = np.stack([bs_pad[r : r + tile, c : c + tile] for r, c in batch_coords], axis=0)
            x = torch.from_numpy(patches).to(device, dtype=torch.float32).unsqueeze(1) / 255.0
            x = (x.repeat(1, 3, 1, 1) - mean) / std
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            for (r, c), pr in zip(batch_coords, probs):
                prob_acc[:, r : r + tile, c : c + tile] += pr * w2d[None, :, :]
                w_acc[r : r + tile, c : c + tile] += w2d

    pred_2m = np.argmax(prob_acc[:, :height, :width], axis=0).astype(np.uint8)
    pred_2m[~valid_gt] = IGNORE

    oa = 100.0 * float((pred_2m[valid_gt] == gt_2m[valid_gt]).mean())
    print(f"  Continuous full-corridor OA = {oa:.2f}% over {valid_gt.sum()/1e6:.2f}M pixels", flush=True)
    return pred_2m[::ds_out, ::ds_out], gt_2m[::ds_out, ::ds_out], 2.0 * ds_out


def main():
    p = argparse.ArgumentParser(description="Continuous 2-m corridor extraction & sliding-window BathyMatch inference")
    p.add_argument("--stage", choices=["extract", "infer"], required=True)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out-raw", type=Path, default=Path("runs/continuous_corridors_raw.npz"))
    p.add_argument("--out-pred", type=Path, default=Path("runs/continuous_whole_area_pred.npz"))
    p.add_argument("--ckpt-region1", type=Path, default=None, help="Deployed 1-ch checkpoint for Region I")
    p.add_argument("--ckpt-region2", type=Path, default=None, help="Deployed 1-ch checkpoint for Region II")
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="dinov2_s")
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--ds-out", type=int, default=2, help="Output spatial decimation factor (2 -> 4-m grid)")
    args = p.parse_args()

    if args.stage == "extract":
        bs_a, ba_a, gt_a, bb_a = extract_region_i(args.raw_dir)
        bs_c, ba_c, gt_c, bb_c = extract_region_ii(args.raw_dir)
        args.out_raw.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out_raw,
            bs_a=bs_a, ba_a=ba_a[::2, ::2], gt_a=gt_a, bb_a=bb_a,
            bs_c=bs_c, ba_c=ba_c[::2, ::2], gt_c=gt_c, bb_c=bb_c,
        )
        print(f"Saved {args.out_raw} ({args.out_raw.stat().st_size / 1e6:.1f} MB)")
    else:
        if args.ckpt_region1 is None or args.ckpt_region2 is None:
            p.error("--ckpt-region1 and --ckpt-region2 are required for --stage infer")
        with np.load(args.out_raw) as z:
            bs_a, gt_a, bb_a = z["bs_a"], z["gt_a"], z["bb_a"]
            bs_c, gt_c, bb_c = z["bs_c"], z["gt_c"], z["bb_c"]

        pr_a, gt_a_ds, px_a = sliding_infer_continuous(bs_a, gt_a, args.ckpt_region1, args.arch, stride=args.stride, ds_out=args.ds_out)
        pr_c, gt_c_ds, px_c = sliding_infer_continuous(bs_c, gt_c, args.ckpt_region2, args.arch, stride=args.stride, ds_out=args.ds_out)

        args.out_pred.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out_pred,
            pr_a=pr_a, gt_a=gt_a_ds, px_a=np.array(px_a), bb_a=bb_a,
            pr_c=pr_c, gt_c=gt_c_ds, px_c=np.array(px_c), bb_c=bb_c,
        )
        print(f"Saved {args.out_pred} ({args.out_pred.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
