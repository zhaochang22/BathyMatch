"""Ablation trainer for bathymetric input channels (water depth vs. local BPI relief & depth-shift augmentation).

Supports:
  --priv-mode depth_slope : [backscatter, depth_norm, slope_norm] (standard)
  --priv-mode slope_bpi   : [backscatter, slope_norm, 0.5*(relief_norm+1)] (depth-free local morphometry)
  --depth-shift-aug-m X   : per-tile random vertical depth shift U[-X, +X] meters during training
"""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from bathymatch.data import (
    RATIOS,
    PrivilegedTileData,
    apply_cutmix_group,
    batches_forever,
    bs_to_float,
    cutmix_mask,
    jitter_backscatter,
    make_loaders,
    normalize_3ch,
    random_hflip,
)
from bathymatch.eval_metrics import UnifiedMetricAccumulator
from bathymatch.models import build_backbone_model, parameter_counts
from bathymatch.train_teacher import build_optimizer, masked_hard_ce, resolve_weights, seed_all, update_ema


def compose_probe_3ch(bs_01, geo_3ch, priv_mode: str):
    """Build [B, 3, H, W] in [0, 1] according to priv_mode."""
    if priv_mode == "depth_slope":
        return torch.cat([bs_01, geo_3ch[:, 0:2]], dim=1)
    if priv_mode == "slope_bpi":
        slope_01 = geo_3ch[:, 1:2]
        bpi_01 = (0.5 * (geo_3ch[:, 2:3] + 1.0)).clamp(0.0, 1.0)
        return torch.cat([bs_01, slope_01, bpi_01], dim=1)
    raise ValueError(f"Unsupported priv_mode: {priv_mode}")


def shift_depth_channel(priv_3ch, shift_norm_max: float):
    """Add uniform per-tile random vertical offset U[-shift_norm_max, +shift_norm_max] to channel 1 (depth)."""
    if shift_norm_max <= 0.0:
        return priv_3ch
    bsz = priv_3ch.shape[0]
    delta = (2.0 * torch.rand(bsz, 1, 1, 1, device=priv_3ch.device) - 1.0) * shift_norm_max
    out = priv_3ch.clone()
    out[:, 1:2] = (out[:, 1:2] + delta).clamp(0.0, 1.0)
    return out


def make_jitter_fn(priv_mode: str, shift_norm_max: float):
    def jitter(priv_3ch):
        ch0 = jitter_backscatter(priv_3ch[:, 0:1])
        ch12 = priv_3ch[:, 1:3]
        if priv_mode == "depth_slope" and shift_norm_max > 0.0:
            bsz = ch12.shape[0]
            delta = (2.0 * torch.rand(bsz, 1, 1, 1, device=ch12.device) - 1.0) * shift_norm_max
            ch1 = (ch12[:, 0:1] + delta + 0.02 * torch.randn_like(ch12[:, 0:1])).clamp(0.0, 1.0)
            ch2 = (ch12[:, 1:2] + 0.02 * torch.randn_like(ch12[:, 1:2])).clamp(0.0, 1.0)
            ch12 = torch.cat([ch1, ch2], dim=1)
        else:
            ch12 = (ch12 + 0.02 * torch.randn_like(ch12)).clamp(0.0, 1.0)
        return torch.cat([ch0, ch12], dim=1)

    return jitter


@torch.inference_mode()
def evaluate_probe_model(model, data: PrivilegedTileData, device, priv_mode: str, split: str = "test", batch_size: int = 8):
    selected = data.indices[split]
    was_training = model.training
    model.eval()
    acc = UnifiedMetricAccumulator(data.names)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for offset in range(0, len(selected), batch_size):
        idx = selected[offset : offset + batch_size]
        bs = bs_to_float(torch.from_numpy(data.images[idx]), device)
        geo = torch.stack(
            [
                torch.from_numpy(data.depth_norm[idx]),
                torch.from_numpy(data.slope_norm[idx]),
                torch.from_numpy(data.relief_norm[idx]),
            ],
            dim=1,
        ).to(device=device, dtype=torch.float32)
        inp = normalize_3ch(compose_probe_3ch(bs, geo, priv_mode))
        labels = torch.from_numpy(data.targets[idx])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(inp)
        acc.update(logits, labels)
    model.train(was_training)
    res = acc.result()
    res.update(parameter_counts(model))
    res.update(
        {
            "input_mode": f"privileged_3ch_{priv_mode}",
            "split": split,
            "tiles": len(selected),
            "precision": "bf16 forward / float32 softmax" if use_amp else "float32",
            "prediction": "raw argmax",
            "postprocessing": None,
        }
    )
    return res


def parse_args():
    p = argparse.ArgumentParser(description="Train 3-ch teacher with depth-free BPI or depth-shift ablation")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--bathy-npz", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="resnet50")
    p.add_argument("--weights", type=str, default=None, help="Path to pretrained backbone weights, 'imagenet', or 'none'")
    p.add_argument("--priv-mode", choices=("depth_slope", "slope_bpi"), required=True)
    p.add_argument("--depth-shift-aug-m", type=float, default=0.0)
    p.add_argument("--labeled-ratio", type=float, choices=RATIOS, default=0.5)
    p.add_argument("--split-json", type=Path, default=None)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--log-every", type=int, default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = True

    data = PrivilegedTileData(args.data, args.bathy_npz, labeled_ratio=args.labeled_ratio, split_json=args.split_json)
    d_lo, d_hi = data.norm_stats["depth_p1_p99_m"]
    d_span = max(d_hi - d_lo, 1e-6)
    shift_norm_max = args.depth_shift_aug_m / d_span if args.priv_mode == "depth_slope" else 0.0
    jitter_fn = make_jitter_fn(args.priv_mode, shift_norm_max)

    train_loader, unlabeled_loader = make_loaders(data, args.batch_size, args.seed)
    _, donor_loader = make_loaders(data, args.batch_size, args.seed + 17)
    labeled_stream = batches_forever(train_loader)
    unlabeled_stream = batches_forever(unlabeled_loader)
    donor_stream = batches_forever(donor_loader)

    weights = resolve_weights(args.arch, args.weights)
    model = build_backbone_model(args.arch, len(data.names), weights=weights).to(device)
    ema_teacher = copy.deepcopy(model).requires_grad_(False)
    ema_teacher.eval()
    optimizer = build_optimizer(model, args.arch, args.lr)

    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "module": "bathymatch.train_teacher_probe",
        "data": str(args.data),
        "bathy_npz": str(args.bathy_npz),
        "arch": args.arch,
        "priv_mode": args.priv_mode,
        "depth_shift_aug_m": args.depth_shift_aug_m,
        "shift_norm_max": shift_norm_max,
        "labeled_ratio": args.labeled_ratio,
        "split_json": None if args.split_json is None else str(args.split_json),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "threshold": args.threshold,
        "use_amp_bf16": use_amp,
        "classes": data.names,
        "split_counts": {k: len(v) for k, v in data.indices.items()},
        "norm_stats": data.norm_stats,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "indices.json").write_text(json.dumps(data.indices) + "\n")

    started = time.perf_counter()
    with (args.output / "train.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "sup", "unsup", "keep_frac", "elapsed_s"])

        for iteration in range(args.steps):
            step = iteration + 1
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * (1.0 - iteration / args.steps) ** 0.9

            raw_l, geo_l, _, target_l, _ = next(labeled_stream)
            raw_u, geo_u, _, _ = next(unlabeled_stream)

            bs_l = bs_to_float(raw_l, device)
            bs_u = bs_to_float(raw_u, device)
            target_l = target_l.to(device=device, dtype=torch.long)

            img_l = compose_probe_3ch(bs_l, geo_l.to(device), args.priv_mode)
            img_u = compose_probe_3ch(bs_u, geo_u.to(device), args.priv_mode)

            img_l, target_l = random_hflip([img_l, target_l])
            (img_u,) = random_hflip([img_u])
            if shift_norm_max > 0.0:
                img_l = shift_depth_channel(img_l, shift_norm_max)

            optimizer.zero_grad(set_to_none=True)

            raw_d, geo_d, _, _ = next(donor_stream)
            bs_d = bs_to_float(raw_d, device)
            img_d = compose_probe_3ch(bs_d, geo_d.to(device), args.priv_mode)
            (img_d,) = random_hflip([img_d])

            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                model.eval()
                donor_logits = model(normalize_3ch(img_d))
                donor_conf, donor_lbl = donor_logits.float().softmax(1).max(1)
            model.train()

            bsz = img_l.shape[0]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                combined = normalize_3ch(torch.cat([img_l, img_u], dim=0))
                main_logits, fp_logits = model(combined, need_fp=True)
                lbl_logits, u_logits = main_logits.split([bsz, img_u.shape[0]], dim=0)
                u_fp_logits = fp_logits[bsz:]

                with torch.no_grad():
                    u_conf, u_lbl = u_logits.detach().float().softmax(1).max(1)

                m1 = cutmix_mask(bsz, img_u.shape[2], img_u.shape[3], device)
                m2 = cutmix_mask(bsz, img_u.shape[2], img_u.shape[3], device)
                s1_img, s1_lbl, s1_conf = apply_cutmix_group(
                    m1, [jitter_fn(img_u), u_lbl, u_conf], [jitter_fn(img_d), donor_lbl, donor_conf]
                )
                s2_img, s2_lbl, s2_conf = apply_cutmix_group(
                    m2, [jitter_fn(img_u), u_lbl, u_conf], [jitter_fn(img_d), donor_lbl, donor_conf]
                )
                s1_logits, s2_logits = model(normalize_3ch(torch.cat([s1_img, s2_img], dim=0))).chunk(2, dim=0)

                sup = F.cross_entropy(lbl_logits.float(), target_l)
                l1 = masked_hard_ce(s1_logits, s1_lbl, s1_conf, args.threshold)
                l2 = masked_hard_ce(s2_logits, s2_lbl, s2_conf, args.threshold)
                lfp = masked_hard_ce(u_fp_logits, u_lbl, u_conf, args.threshold)
                unsup = 0.25 * l1 + 0.25 * l2 + 0.5 * lfp
                loss = 0.5 * (sup + unsup)

            loss.backward()
            optimizer.step()
            update_ema(model, ema_teacher, step)

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                keep_frac = float((u_conf >= args.threshold).float().mean().item())
                elapsed = time.perf_counter() - started
                writer.writerow([step, f"{loss.item():.5f}", f"{sup.item():.5f}", f"{unsup.item():.5f}", f"{keep_frac:.4f}", f"{elapsed:.1f}"])
                f.flush()
                print(
                    f"[{args.output.name}] step {step}/{args.steps} "
                    f"loss={loss.item():.4f} sup={sup.item():.4f} unsup={unsup.item():.4f} "
                    f"keep={keep_frac:.1%} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    torch.save(model.state_dict(), args.output / "model.pt")
    torch.save(ema_teacher.state_dict(), args.output / "ema_teacher.pt")

    student_metrics = evaluate_probe_model(model, data, device, args.priv_mode, split="test")
    ema_metrics = evaluate_probe_model(ema_teacher, data, device, args.priv_mode, split="test")
    summary = {
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "student_test": student_metrics,
        "ema_teacher_test": ema_metrics,
    }
    if "val" in data.indices and data.indices["val"]:
        summary["student_val"] = evaluate_probe_model(model, data, device, args.priv_mode, split="val")
        summary["ema_teacher_val"] = evaluate_probe_model(ema_teacher, data, device, args.priv_mode, split="val")
    (args.output / "test_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"DONE [{args.output.name}] "
        f"ema_test mIoU={ema_metrics['miou_pct']:.2f}% OA={ema_metrics['oa_pct']:.2f}% NLL={ema_metrics['nll']:.3f} ECE={ema_metrics['ece_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
