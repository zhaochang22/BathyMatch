"""Dataset loading, split-isolated bathymetric normalization, and CutMix/radiometric augmentations."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


RATIOS = (0.5, 0.2, 0.1)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def split_indices(path, labeled_ratio):
    """Build standard tile-level labeled/unlabeled/test index lists from tiles.csv."""
    if labeled_ratio not in RATIOS:
        raise ValueError(f"labeled_ratio must be one of {RATIOS}")
    with (Path(path) / "tiles.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    identifiers = [int(row["index"]) for row in rows]
    if sorted(identifiers) != list(range(len(rows))):
        raise ValueError("Manifest indices must be unique and cover the NPZ rows")
    if any(row["split"] not in ("train", "test") for row in rows):
        raise ValueError("Unexpected manifest split")
    ranked = sorted(
        (int(row["label_rank"]), int(row["index"]))
        for row in rows
        if row["split"] == "train"
    )
    labeled = [index for _, index in ranked[: int(len(ranked) * labeled_ratio)]]
    test = [int(row["index"]) for row in rows if row["split"] == "test"]
    used = set(labeled) | set(test)
    unlabeled = [index for index in range(len(rows)) if index not in used]
    sets = [set(selected) for selected in (labeled, unlabeled, test)]
    if not all(sets) or any(
        sets[a] & sets[b] for a, b in ((0, 1), (0, 2), (1, 2))
    ):
        raise ValueError("Empty or overlapping splits")
    return {"labeled_train": labeled, "unlabeled_train": unlabeled, "test": test}


def compute_local_relief(depth_norm, valid_mask, kernel_size=15):
    """Compute local Bathymetric Position Index (BPI) on normalized depth [N, H, W]."""
    x = torch.from_numpy(depth_norm).unsqueeze(1)
    m = torch.from_numpy(valid_mask.astype(np.float32)).unsqueeze(1)
    pad = kernel_size // 2
    num = F.avg_pool2d(x * m, kernel_size, stride=1, padding=pad, count_include_pad=False)
    den = F.avg_pool2d(m, kernel_size, stride=1, padding=pad, count_include_pad=False).clamp_min(1e-6)
    local_mean = num / den
    relief = (x - local_mean) * m
    return relief.squeeze(1).numpy()


class PrivilegedTileData:
    """Loads backscatter tiles plus strictly split-isolated normalized bathymetry, slope, and BPI."""

    def __init__(self, data_dir, bathy_npz, labeled_ratio=0.5, split_json=None):
        self.path = Path(data_dir).resolve()
        self.bathy_path = Path(bathy_npz).resolve()
        self.labeled_ratio = labeled_ratio
        self.split_json = None if split_json is None else Path(split_json).resolve()
        self.metadata = json.loads((self.path / "metadata.json").read_text())
        classes = self.metadata["classes"]
        if [entry["id"] for entry in classes] != list(range(len(classes))):
            raise ValueError("Expected contiguous class IDs starting at 0")
        self.names = [entry["name"] for entry in classes]
        if self.split_json is not None:
            raw_splits = json.loads(self.split_json.read_text())
            self.indices = {k: [int(i) for i in v] for k, v in raw_splits.items()}
            required = ("labeled_train", "unlabeled_train", "test")
            if not all(k in self.indices and self.indices[k] for k in required):
                raise ValueError(f"split_json must define non-empty {required}")
            keys = list(self.indices.keys())
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    if set(self.indices[keys[i]]) & set(self.indices[keys[j]]):
                        raise ValueError(f"Overlapping splits in split_json: {keys[i]} vs {keys[j]}")
        else:
            self.indices = split_indices(self.path, labeled_ratio)

        with np.load(self.path / "tiles.npz", allow_pickle=False) as archive:
            self.images = archive["backscatter"]
            self.targets = archive["target"]
        count = self.images.shape[0]
        if self.images.shape != self.targets.shape or self.images.shape[1:] != (128, 128):
            raise ValueError("Image and target dimensions disagree")
        if self.split_json is None and sum(map(len, self.indices.values())) != count:
            raise ValueError("Manifest dimensions disagree with NPZ count")

        with np.load(self.bathy_path, allow_pickle=False) as bathy:
            tile_ids = bathy["tile_ids"]
            if not np.array_equal(tile_ids, np.arange(count, dtype=tile_ids.dtype)):
                raise ValueError("Bathymetry tile_ids do not align 1-to-1 with tiles.npz")
            raw_depth = bathy["bathymetry_m"].astype(np.float32)
            raw_slope = bathy["slope_deg"].astype(np.float32)
            depth_valid = bathy["bathymetry_valid"].astype(bool)
            slope_valid = bathy["slope_valid"].astype(bool)

        # Compute normalization bounds strictly on active labeled_train split (zero leakage).
        lbl_idx = np.asarray(self.indices["labeled_train"], dtype=np.int64)
        lbl_depth = raw_depth[lbl_idx][depth_valid[lbl_idx]]
        lbl_slope = raw_slope[lbl_idx][slope_valid[lbl_idx]]
        if lbl_depth.size == 0 or lbl_slope.size == 0:
            raise ValueError("No valid bathymetry/slope pixels in labeled_train")

        d_lo, d_hi = [float(v) for v in np.percentile(lbl_depth, [1.0, 99.0])]
        s_lo, s_hi = [float(v) for v in np.percentile(lbl_slope, [0.0, 99.0])]
        d_span = max(d_hi - d_lo, 1e-6)
        s_span = max(s_hi - s_lo, 1e-6)

        depth_norm = np.clip((raw_depth - d_lo) / d_span, 0.0, 1.0)
        depth_norm = np.where(depth_valid, depth_norm, 0.5).astype(np.float32)
        slope_norm = np.clip((raw_slope - s_lo) / s_span, 0.0, 1.0)
        slope_norm = np.where(slope_valid, slope_norm, 0.0).astype(np.float32)

        raw_relief = compute_local_relief(depth_norm, depth_valid, kernel_size=15)
        lbl_relief = np.abs(raw_relief[lbl_idx][depth_valid[lbl_idx]])
        r_scale = max(float(np.percentile(lbl_relief, 99.0)), 1e-4)
        relief_norm = np.clip(raw_relief / r_scale, -1.0, 1.0).astype(np.float32)
        relief_norm = np.where(depth_valid, relief_norm, 0.0).astype(np.float32)

        self.depth_norm = depth_norm
        self.slope_norm = slope_norm
        self.relief_norm = relief_norm
        self.geo_valid = (depth_valid & slope_valid).astype(np.float32)
        self.norm_stats = {
            "labeled_tile_count": len(lbl_idx),
            "depth_p1_p99_m": [d_lo, d_hi],
            "slope_p0_p99_deg": [s_lo, s_hi],
            "relief_abs_p99_norm": r_scale,
        }


class PrivilegedSubset(Dataset):
    def __init__(self, data: PrivilegedTileData, split: str):
        self.data = data
        self.split = split
        self.indices = data.indices[split]
        self.with_targets = split != "unlabeled_train"

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        idx = self.indices[pos]
        bs = torch.from_numpy(self.data.images[idx])  # uint8 [H, W]
        geo = torch.stack(
            [
                torch.from_numpy(self.data.depth_norm[idx]),
                torch.from_numpy(self.data.slope_norm[idx]),
                torch.from_numpy(self.data.relief_norm[idx]),
            ],
            dim=0,
        )  # float32 [3, H, W]
        valid = torch.from_numpy(self.data.geo_valid[idx])  # float32 [H, W]
        if self.with_targets:
            target = torch.from_numpy(self.data.targets[idx]).long()
            return bs, geo, valid, target, idx
        return bs, geo, valid, idx


def make_loaders(data: PrivilegedTileData, batch_size: int, seed: int):
    loaders = []
    for offset, split in enumerate(("labeled_train", "unlabeled_train")):
        loader = DataLoader(
            PrivilegedSubset(data, split),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=False,
            generator=torch.Generator().manual_seed(seed + offset),
        )
        if not len(loader):
            raise ValueError(f"Split {split} has fewer tiles than batch_size={batch_size}")
        loaders.append(loader)
    return tuple(loaders)


def batches_forever(loader):
    while True:
        yield from loader


def bs_to_float(raw_bs, device):
    return raw_bs.to(device=device, dtype=torch.float32)[:, None] / 255.0


def normalize_3ch(images):
    """Apply standard ImageNet normalization to [B, 3, H, W] or [B, 1, H, W] tensors in [0, 1]."""
    mean = images.new_tensor(IMAGENET_MEAN)[None, :, None, None]
    std = images.new_tensor(IMAGENET_STD)[None, :, None, None]
    return ((images - mean) / std).contiguous()


def compose_privileged_3ch(bs_01, geo_3ch):
    """Build [B, 3, H, W] = [backscatter, depth_norm, slope_norm] in [0, 1]."""
    return torch.cat([bs_01, geo_3ch[:, 0:2]], dim=1)


def random_hflip(tensors):
    """Apply identical per-sample horizontal flip to a list of [B, ...] tensors."""
    bsz = tensors[0].shape[0]
    device = tensors[0].device
    selected = torch.rand(bsz, device=device) < 0.5
    out = []
    for t in tensors:
        if t is None:
            out.append(None)
        else:
            mask = selected.view(bsz, *([1] * (t.ndim - 1)))
            out.append(torch.where(mask, t.flip(-1), t))
    return out


def cutmix_mask(batch, height, width, device, probability=0.5):
    mask = torch.zeros(batch, height, width, dtype=torch.bool, device=device)
    for index in range(batch):
        if torch.rand(()) > probability:
            continue
        area = float(torch.empty(()).uniform_(0.02, 0.4)) * height * width
        while True:
            aspect = float(torch.empty(()).uniform_(0.3, 1.0 / 0.3))
            box_w = int(math.sqrt(area / aspect))
            box_h = int(math.sqrt(area * aspect))
            left = int(torch.randint(width, ()))
            top = int(torch.randint(height, ()))
            if left + box_w <= width and top + box_h <= height:
                mask[index, top : top + box_h, left : left + box_w] = True
                break
    return mask


def jitter_backscatter(bs_01):
    contrast = 0.6 + 0.8 * torch.rand(bs_01.shape[0], 1, 1, 1, device=bs_01.device)
    center = bs_01.mean(dim=(-2, -1), keepdim=True)
    return ((bs_01 - center) * contrast + center).clamp(0.0, 1.0)


def jitter_privileged_3ch(priv_3ch):
    """Jitter backscatter contrast (ch0) and add mild sounding noise to depth/slope (ch1-2)."""
    ch0 = jitter_backscatter(priv_3ch[:, 0:1])
    noise = 0.02 * torch.randn_like(priv_3ch[:, 1:3])
    ch12 = (priv_3ch[:, 1:3] + noise).clamp(0.0, 1.0)
    return torch.cat([ch0, ch12], dim=1)


def apply_cutmix_group(mask, tensors, donor_tensors=None):
    """Mix a group of tensors [B, ...] with donor (or batch-flipped self) under spatial mask [B, H, W]."""
    out = []
    for idx, t in enumerate(tensors):
        if t is None:
            out.append(None)
            continue
        donor = t.flip(0) if donor_tensors is None else donor_tensors[idx]
        if t.ndim == 4:
            m = mask[:, None, :, :]
        elif t.ndim == 3:
            m = mask
        else:
            raise ValueError(f"Unsupported tensor rank for CutMix: {t.ndim}")
        out.append(torch.where(m, donor, t))
    return out
