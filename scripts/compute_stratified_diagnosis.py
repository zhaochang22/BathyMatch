#!/usr/bin/env python3
"""Compute seafloor slope-stratified and water-depth-stratified OA and 20-bin ECE on test tiles.

Example:
    python scripts/compute_stratified_diagnosis.py \
        --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
        --ckpt runs/region1_r05_bathymatch_r50_s42/ema_student.pt \
        --arch resnet50 --input-mode 1ch --name bm_r50 \
        --output runs/stratified_diagnosis_region1.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bathymatch.data import RATIOS, PrivilegedTileData
from bathymatch.models import build_backbone_model


def compute_ece(conf, correct, n_bins=20):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(conf)
    if total == 0:
        return 0.0
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return 100.0 * ece


def load_ckpt_state(path: Path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        if "teacher" in obj and isinstance(obj["teacher"], dict):
            return obj["teacher"]
        if "model" in obj and isinstance(obj["model"], dict):
            return obj["model"]
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"]
    return obj


@torch.inference_mode()
def infer_test_probs(model, ds: PrivilegedTileData, test_ids, mode: str, device, batch_size: int = 16):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    n = len(test_ids)
    preds = np.empty((n, 128, 128), dtype=np.uint8)
    confs = np.empty((n, 128, 128), dtype=np.float32)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for i in range(0, n, batch_size):
        idxs = test_ids[i : i + batch_size]
        b = torch.from_numpy(ds.images[idxs]).float().to(device) / 255.0
        if mode == "3ch":
            d = torch.from_numpy(ds.depth_norm[idxs]).float().to(device)
            s = torch.from_numpy(ds.slope_norm[idxs]).float().to(device)
            x = torch.stack([b, d, s], dim=1)
        else:
            x = b.unsqueeze(1).repeat(1, 3, 1, 1)
        x = (x - mean) / std
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        probs = F.softmax(logits.float(), dim=1)
        c_max, p_cls = probs.max(dim=1)
        preds[i : i + batch_size] = p_cls.cpu().numpy().astype(np.uint8)
        confs[i : i + batch_size] = c_max.cpu().numpy().astype(np.float32)
    return preds, confs


def parse_args():
    p = argparse.ArgumentParser(description="Slope- and depth-stratified OA and ECE evaluation")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--bathy-npz", type=Path, required=True)
    p.add_argument("--labeled-ratio", type=float, choices=RATIOS, default=0.5)
    p.add_argument("--split-json", type=Path, default=None)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="resnet50")
    p.add_argument("--input-mode", choices=("1ch", "3ch"), default="1ch")
    p.add_argument("--name", type=str, default="bathymatch")
    p.add_argument(
        "--manifest-json",
        type=Path,
        default=None,
        help="Optional JSON list of {name, arch, input_mode, ckpt} dicts",
    )
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--output", type=Path, default=Path("runs/stratified_diagnosis.json"))
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PrivilegedTileData(args.data, args.bathy_npz, labeled_ratio=args.labeled_ratio, split_json=args.split_json)
    test_ids = np.asarray(ds.indices["test"], dtype=np.int64)
    gt = ds.targets[test_ids]
    with np.load(args.bathy_npz, allow_pickle=False) as bnpz:
        depth_m = np.abs(bnpz["bathymetry_m"][test_ids].astype(np.float32))
        slope_deg = bnpz["slope_deg"][test_ids].astype(np.float32)
    valid = (ds.geo_valid[test_ids] > 0.5) & np.isfinite(depth_m) & np.isfinite(slope_deg) & (gt < len(ds.names))

    slope_bins = [
        ("Flat (<1 deg)", (slope_deg < 1.0)),
        ("Gentle (1-3 deg)", (slope_deg >= 1.0) & (slope_deg < 3.0)),
        ("Moderate (3-6 deg)", (slope_deg >= 3.0) & (slope_deg < 6.0)),
        ("Steep (>6 deg)", (slope_deg >= 6.0)),
    ]
    depth_bins = [
        ("Shallow (<30 m)", (depth_m < 30.0)),
        ("Inner (30-55 m)", (depth_m >= 30.0) & (depth_m < 55.0)),
        ("Mid (55-80 m)", (depth_m >= 55.0) & (depth_m < 80.0)),
        ("Outer (>80 m)", (depth_m >= 80.0)),
    ]

    if args.manifest_json is not None:
        model_specs = json.loads(args.manifest_json.read_text())
    elif args.ckpt is not None:
        model_specs = [
            {"name": args.name, "arch": args.arch, "input_mode": args.input_mode, "ckpt": str(args.ckpt)}
        ]
    else:
        raise ValueError("Provide either --ckpt or --manifest-json")

    results = {"n_bins": args.n_bins, "slope_bins": [], "depth_bins": [], "models": {}}
    for lbl, m in slope_bins:
        results["slope_bins"].append({"label": lbl, "share_pct": round(100.0 * float((valid & m).sum()) / float(valid.sum()), 2)})
    for lbl, m in depth_bins:
        results["depth_bins"].append({"label": lbl, "share_pct": round(100.0 * float((valid & m).sum()) / float(valid.sum()), 2)})

    for spec in model_specs:
        key = spec["name"]
        arch = spec["arch"]
        mode = spec["input_mode"]
        ckpt = Path(spec["ckpt"])
        if not ckpt.exists():
            print(f"MISSING {key}: {ckpt}")
            continue
        model = build_backbone_model(arch, classes=len(ds.names), weights=None)
        model.load_state_dict(load_ckpt_state(ckpt), strict=True)
        model.to(device).eval()
        preds, confs = infer_test_probs(model, ds, test_ids, mode, device)
        correct = preds == gt

        s_oa, s_ece, d_oa, d_ece = [], [], [], []
        for _, bm in slope_bins:
            m = valid & bm
            s_oa.append(round(100.0 * float(correct[m].mean()), 2))
            s_ece.append(round(compute_ece(confs[m], correct[m], n_bins=args.n_bins), 2))
        for _, bm in depth_bins:
            m = valid & bm
            d_oa.append(round(100.0 * float(correct[m].mean()), 2))
            d_ece.append(round(compute_ece(confs[m], correct[m], n_bins=args.n_bins), 2))

        results["models"][key] = {
            "slope_oa": s_oa,
            "slope_ece": s_ece,
            "depth_oa": d_oa,
            "depth_ece": d_ece,
        }
        print(f"[{key:10s}] Slope OA={s_oa} ECE={s_ece} | Depth OA={d_oa} ECE={d_ece}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
