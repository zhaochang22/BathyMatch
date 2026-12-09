"""Stage 0: Train a 3-channel bathymetry-assisted teacher (or 1-channel UniMatch baseline).

Example:
    python -m bathymatch.train_teacher \
        --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
        --output runs/region1_r05_teacher_r50_s42 \
        --arch resnet50 --input-mode privileged_3ch --labeled-ratio 0.5 --steps 20000 --seed 42
"""

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bathymatch.data import (
    RATIOS,
    PrivilegedTileData,
    apply_cutmix_group,
    batches_forever,
    bs_to_float,
    compose_privileged_3ch,
    cutmix_mask,
    jitter_backscatter,
    jitter_privileged_3ch,
    make_loaders,
    normalize_3ch,
    random_hflip,
)
from bathymatch.eval_metrics import evaluate_model
from bathymatch.models import build_backbone_model


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_weights(arch: str, weights_arg: str = None):
    """Resolve pretrained encoder weights from CLI arg, local data/pretrained/, or torchvision/hub."""
    if weights_arg is not None:
        if weights_arg.lower() == "none":
            return None
        if weights_arg.lower() in ("imagenet", "pretrained", "hub"):
            return weights_arg.lower()
        return Path(weights_arg)
    local_default = Path("data/pretrained") / (
        "dinov2_small.pth" if arch == "dinov2_s" else "resnet50-11ad3fa6.pth"
    )
    if local_default.is_file():
        return local_default
    return "imagenet"


def build_optimizer(model, arch: str, lr: float = None):
    if arch == "dinov2_s":
        rate, mult = (5e-6 if lr is None else lr), 40
        backbone = list(model.backbone.parameters())
        other = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        groups = [
            {"params": backbone, "lr": rate, "initial_lr": rate},
            {"params": other, "lr": rate * mult, "initial_lr": rate * mult},
        ]
        return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.01)

    rate, mult = (0.001 if lr is None else lr), 10
    backbone = list(model.backbone.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    groups = [
        {"params": backbone, "lr": rate, "initial_lr": rate},
        {"params": other, "lr": rate * mult, "initial_lr": rate * mult},
    ]
    return torch.optim.SGD(groups, momentum=0.9, weight_decay=5e-4)


@torch.no_grad()
def update_ema(student, teacher, step: int, cap: float = 0.996):
    alpha = min(1.0 - 1.0 / (step + 1), cap)
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.mul_(alpha).add_(ps.detach(), alpha=1.0 - alpha)
    for bs, bt in zip(student.buffers(), teacher.buffers()):
        if bt.is_floating_point():
            bt.mul_(alpha).add_(bs.detach(), alpha=1.0 - alpha)
        else:
            bt.copy_(bs)


def masked_hard_ce(logits, labels, conf, threshold=0.95):
    loss = F.cross_entropy(logits.float(), labels, reduction="none")
    return (loss * (conf >= threshold)).mean()


def parse_args():
    p = argparse.ArgumentParser(description="Stage 0: Train Bathymetry-Assisted 3-Ch Teacher or 1-Ch UniMatch Baseline")
    p.add_argument("--data", type=Path, required=True, help="Dataset directory containing tiles.npz, tiles.csv, metadata.json")
    p.add_argument("--bathy-npz", type=Path, required=True, help="Co-registered bathymetry/slope NPZ aligned to tiles.npz")
    p.add_argument("--output", type=Path, required=True, help="Output directory for checkpoints and metrics")
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="resnet50")
    p.add_argument("--weights", type=str, default=None, help="Path to pretrained backbone weights, 'imagenet', or 'none'")
    p.add_argument("--input-mode", choices=("privileged_3ch", "single_channel"), default="privileged_3ch")
    p.add_argument("--labeled-ratio", type=float, choices=RATIOS, default=0.5)
    p.add_argument("--split-json", type=Path, default=None, help="Optional spatial-block split JSON")
    p.add_argument("--supervised-only", action="store_true", default=False)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--log-every", type=int, default=500)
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
        "module": "bathymatch.train_teacher",
        "data": str(args.data),
        "bathy_npz": str(args.bathy_npz),
        "arch": args.arch,
        "input_mode": args.input_mode,
        "labeled_ratio": args.labeled_ratio,
        "split_json": None if args.split_json is None else str(args.split_json),
        "supervised_only": args.supervised_only,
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

            if args.input_mode == "privileged_3ch":
                img_l = compose_privileged_3ch(bs_l, geo_l.to(device))
                img_u = compose_privileged_3ch(bs_u, geo_u.to(device))
                jitter_fn = jitter_privileged_3ch
            else:
                img_l = bs_l
                img_u = bs_u
                jitter_fn = jitter_backscatter

            img_l, target_l = random_hflip([img_l, target_l])
            (img_u,) = random_hflip([img_u])

            optimizer.zero_grad(set_to_none=True)

            if args.supervised_only:
                model.train()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    lbl_logits = model(normalize_3ch(img_l))
                    sup = F.cross_entropy(lbl_logits.float(), target_l)
                    unsup = sup.new_zeros(())
                    loss = sup
                u_conf = torch.zeros(1, device=device)
            elif args.arch == "resnet50":
                raw_d, geo_d, _, _ = next(donor_stream)
                bs_d = bs_to_float(raw_d, device)
                img_d = compose_privileged_3ch(bs_d, geo_d.to(device)) if args.input_mode == "privileged_3ch" else bs_d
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
            else:
                # UniMatch-V2 (DINOv2-Small/DPT with EMA teacher + complementary channel dropout)
                model.train()
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    u_logits = ema_teacher(normalize_3ch(img_u))
                    u_conf, u_lbl = u_logits.float().softmax(1).max(1)
                bsz = img_u.shape[0]
                m1 = cutmix_mask(bsz, img_u.shape[2], img_u.shape[3], device)
                m2 = cutmix_mask(bsz, img_u.shape[2], img_u.shape[3], device)
                s1_img, s1_lbl, s1_conf = apply_cutmix_group(m1, [jitter_fn(img_u), u_lbl, u_conf])
                s2_img, s2_lbl, s2_conf = apply_cutmix_group(m2, [jitter_fn(img_u), u_lbl, u_conf])

                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    lbl_logits = model(normalize_3ch(img_l))
                    s1_logits, s2_logits = model(normalize_3ch(torch.cat([s1_img, s2_img], dim=0)), comp_drop=True).chunk(2, dim=0)
                    sup = F.cross_entropy(lbl_logits.float(), target_l)
                    l1 = masked_hard_ce(s1_logits, s1_lbl, s1_conf, args.threshold)
                    l2 = masked_hard_ce(s2_logits, s2_lbl, s2_conf, args.threshold)
                    unsup = 0.5 * (l1 + l2)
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

    student_metrics = evaluate_model(model, data, device, input_mode=args.input_mode, split="test")
    ema_metrics = evaluate_model(ema_teacher, data, device, input_mode=args.input_mode, split="test")
    summary = {
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "student_test": student_metrics,
        "ema_teacher_test": ema_metrics,
    }
    if "val" in data.indices and data.indices["val"]:
        summary["student_val"] = evaluate_model(model, data, device, input_mode=args.input_mode, split="val")
        summary["ema_teacher_val"] = evaluate_model(ema_teacher, data, device, input_mode=args.input_mode, split="val")
    (args.output / "test_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"DONE [{args.output.name}] "
        f"student mIoU={student_metrics['miou_pct']:.2f}% OA={student_metrics['oa_pct']:.2f}% ECE={student_metrics['ece_pct']:.2f}% BE3={student_metrics['be3_pct']:.2f}% | "
        f"ema mIoU={ema_metrics['miou_pct']:.2f}% OA={ema_metrics['oa_pct']:.2f}% ECE={ema_metrics['ece_pct']:.2f}% BE3={ema_metrics['be3_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
