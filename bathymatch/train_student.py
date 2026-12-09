"""Stage 1: Train a Backscatter-Only Student via BathyMatch.

Combines disagreement-aware acoustic-bathymetric log-linear pooling, cross-modal feature
alignment, and training-only bathymetric terrain regression. At deployment time (Stage 2),
ONLY the bare backscatter-only student weights (`ema_student.pt` / `model.pt`) are retained:
zero extra parameters, zero bathymetry requirement, zero inference latency overhead.

Example:
    python -m bathymatch.train_student \
        --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
        --teacher-ckpt runs/region1_r05_teacher_r50_s42/ema_teacher.pt \
        --output runs/region1_r05_bathymatch_r50_s42 \
        --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42
"""

import argparse
import copy
import csv
import json
import math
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
    make_loaders,
    normalize_3ch,
    random_hflip,
)
from bathymatch.eval_metrics import evaluate_model
from bathymatch.models import (
    PrivilegedAuxHeads,
    build_backbone_model,
    feature_dim_for,
    forward_with_features,
)
from bathymatch.train_teacher import resolve_weights


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(student, aux_heads, arch: str, lr: float = None):
    if arch == "dinov2_s":
        rate, mult = (5e-6 if lr is None else lr), 40
        backbone = list(student.backbone.parameters())
        other = [p for n, p in student.named_parameters() if not n.startswith("backbone.")]
        if aux_heads is not None:
            other += list(aux_heads.parameters())
        groups = [
            {"params": backbone, "lr": rate, "initial_lr": rate},
            {"params": other, "lr": rate * mult, "initial_lr": rate * mult},
        ]
        return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.01)

    rate, mult = (0.001 if lr is None else lr), 10
    backbone = list(student.backbone.parameters())
    other = [p for n, p in student.named_parameters() if not n.startswith("backbone.")]
    if aux_heads is not None:
        other += list(aux_heads.parameters())
    groups = [
        {"params": backbone, "lr": rate, "initial_lr": rate},
        {"params": other, "lr": rate * mult, "initial_lr": rate * mult},
    ]
    return torch.optim.SGD(groups, momentum=0.9, weight_decay=5e-4)


@torch.no_grad()
def update_ema(student, ema_teacher, step: int, cap: float = 0.996):
    alpha = min(1.0 - 1.0 / (step + 1), cap)
    for ps, pt in zip(student.parameters(), ema_teacher.parameters()):
        pt.mul_(alpha).add_(ps.detach(), alpha=1.0 - alpha)
    for bs, bt in zip(student.buffers(), ema_teacher.buffers()):
        if bt.is_floating_point():
            bt.mul_(alpha).add_(bs.detach(), alpha=1.0 - alpha)
        else:
            bt.copy_(bs)


@torch.no_grad()
def variational_cross_modal_posterior(
    acoust_logits,
    priv_logits,
    alpha: float,
    priv_temp: float,
    acoust_temp: float,
    tau_w: float,
    kappa: float,
    disable_entropy_weight: bool = False,
):
    """Closed-form log-linear consensus Q* (KL barycenter) and reliability weight w*.

    Q* = argmin_Q (1 - alpha) KL(Q || q_acoust) + alpha KL(Q || q_priv)
       => log Q* = log_softmax((1 - alpha) log q_acoust + alpha log q_priv)
    w* = exp(-(h(Q*) + kappa * KL(Q* || q_acoust)) / tau_w)
    """
    log_qa = F.log_softmax(acoust_logits.float() / acoust_temp, dim=1)
    if priv_logits is None or alpha <= 0.0:
        log_q = log_qa
    elif alpha >= 1.0:
        log_q = F.log_softmax(priv_logits.float() / priv_temp, dim=1)
    else:
        log_qp = F.log_softmax(priv_logits.float() / priv_temp, dim=1)
        log_q = F.log_softmax((1.0 - alpha) * log_qa + alpha * log_qp, dim=1)

    q_star = log_q.exp()
    num_classes = q_star.shape[1]
    entropy = -(q_star * log_q).sum(dim=1)
    norm_entropy = (entropy / math.log(num_classes)).clamp(0.0, 1.0)

    if priv_logits is None or alpha <= 0.0 or kappa <= 0.0:
        kl_gap = torch.zeros_like(norm_entropy)
    else:
        kl_gap = (q_star * (log_q - log_qa)).sum(dim=1).clamp_min(0.0)

    if tau_w > 0.0:
        h_term = 0.0 if disable_entropy_weight else norm_entropy
        weights = torch.exp(-(h_term + kappa * kl_gap) / tau_w)
    else:
        weights = torch.ones_like(norm_entropy)

    return q_star, weights, norm_entropy.mean(), kl_gap.mean()


def soft_distill_loss(student_logits, target_probs, pixel_weights):
    log_p = F.log_softmax(student_logits.float(), dim=1)
    per_pixel = -(target_probs.detach().float() * log_p).sum(dim=1)
    return (per_pixel * pixel_weights.detach().float()).mean()


def feature_distill_loss(student_feat, teacher_feat, aux_heads):
    proj = aux_heads.project_features(student_feat.float())
    target = teacher_feat.detach().float()
    if proj.shape[-2:] != target.shape[-2:]:
        proj = F.interpolate(proj, size=target.shape[-2:], mode="bilinear", align_corners=True)
    cos = F.cosine_similarity(proj, target, dim=1)
    return (1.0 - cos).mean()


def geometry_aux_loss(student_feat, geo_target, geo_valid, aux_heads):
    pred = aux_heads.predict_geometry(student_feat.float(), geo_target.shape[-2:])
    per_pix = F.smooth_l1_loss(pred, geo_target.float(), reduction="none", beta=0.1).mean(dim=1)
    valid = geo_valid.float()
    return (per_pix * valid).sum() / valid.sum().clamp_min(1.0)


def parse_args():
    p = argparse.ArgumentParser(description="Stage 1: Train Backscatter-Only Student via BathyMatch")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--bathy-npz", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--teacher-ckpt", type=Path, default=None, help="Fixed Stage-0 3-ch teacher weights (ema_teacher.pt)")
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="resnet50")
    p.add_argument("--weights", type=str, default=None, help="Path to pretrained backbone weights, 'imagenet', or 'none'")
    p.add_argument("--labeled-ratio", type=float, choices=RATIOS, default=0.5)
    p.add_argument("--split-json", type=Path, default=None)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=None)
    # Disagreement-aware acoustic-bathymetric pooling parameters
    p.add_argument("--alpha", type=float, default=0.70, help="Bathymetry-assisted teacher weight in log-linear pooling")
    p.add_argument("--alpha-warmup-steps", type=int, default=2000, help="Linearly ramp alpha 1.0->alpha and kappa 0->kappa")
    p.add_argument("--priv-temp", type=float, default=1.5, help="Temperature T_priv on teacher logits")
    p.add_argument("--acoust-temp", type=float, default=1.0, help="Temperature T_acoust on acoustic EMA logits")
    p.add_argument("--tau-w", type=float, default=0.50, help="Reliability weighting temperature tau_w (0 disables)")
    p.add_argument("--kappa", type=float, default=0.50, help="Acoustic-bathymetric disagreement damping kappa (use 0.25 for spatial-block transfer)")
    p.add_argument("--disable-entropy-weight", action="store_true", default=False, help="Ablation: disagreement term only (h_n=0)")
    # Training-only auxiliary terrain supervision weights
    p.add_argument("--lambda-unsup", type=float, default=1.0)
    p.add_argument("--lambda-feat", type=float, default=0.5)
    p.add_argument("--lambda-geo", type=float, default=0.5)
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
    student = build_backbone_model(args.arch, len(data.names), weights=weights).to(device)
    acoust_ema = copy.deepcopy(student).requires_grad_(False)
    acoust_ema.eval()

    priv_teacher = None
    if args.teacher_ckpt is not None:
        priv_teacher = build_backbone_model(args.arch, len(data.names), weights=None).to(device)
        priv_teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True), strict=True)
        priv_teacher.requires_grad_(False)
        priv_teacher.eval()

    need_aux = (args.lambda_feat > 0 and priv_teacher is not None) or (args.lambda_geo > 0)
    aux_heads = PrivilegedAuxHeads(feature_dim_for(args.arch), geo_channels=3).to(device) if need_aux else None

    optimizer = build_optimizer(student, aux_heads, args.arch, args.lr)

    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "module": "bathymatch.train_student",
        "data": str(args.data),
        "bathy_npz": str(args.bathy_npz),
        "teacher_ckpt": None if args.teacher_ckpt is None else str(args.teacher_ckpt),
        "arch": args.arch,
        "input_mode": "single_channel",
        "labeled_ratio": args.labeled_ratio,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "alpha": args.alpha,
        "alpha_warmup_steps": args.alpha_warmup_steps,
        "priv_temp": args.priv_temp,
        "acoust_temp": args.acoust_temp,
        "tau_w": args.tau_w,
        "kappa": args.kappa,
        "disable_entropy_weight": args.disable_entropy_weight,
        "split_json": None if args.split_json is None else str(args.split_json),
        "lambda_unsup": args.lambda_unsup,
        "lambda_feat": args.lambda_feat,
        "lambda_geo": args.lambda_geo,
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
        writer.writerow(["step", "loss", "sup", "unsup", "feat", "geo", "w_mean", "h_mean", "kl_gap", "elapsed_s"])

        for iteration in range(args.steps):
            step = iteration + 1
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * (1.0 - iteration / args.steps) ** 0.9

            if priv_teacher is not None and args.alpha > 0.0:
                if args.alpha_warmup_steps > 0 and step <= args.alpha_warmup_steps:
                    frac = step / args.alpha_warmup_steps
                    cur_alpha = 1.0 - (1.0 - args.alpha) * frac
                    cur_kappa = args.kappa * frac
                else:
                    cur_alpha = args.alpha
                    cur_kappa = args.kappa
            else:
                cur_alpha = 0.0
                cur_kappa = 0.0

            raw_l, geo_l, val_l, target_l, _ = next(labeled_stream)
            raw_u, geo_u, val_u, _ = next(unlabeled_stream)
            raw_d, geo_d, _, _ = next(donor_stream)

            bs_l = bs_to_float(raw_l, device)
            geo_l = geo_l.to(device=device, dtype=torch.float32)
            val_l = val_l.to(device=device, dtype=torch.float32)
            target_l = target_l.to(device=device, dtype=torch.long)

            bs_u = bs_to_float(raw_u, device)
            geo_u = geo_u.to(device=device, dtype=torch.float32)
            val_u = val_u.to(device=device, dtype=torch.float32)

            bs_d = bs_to_float(raw_d, device)
            geo_d = geo_d.to(device=device, dtype=torch.float32)

            bs_l, geo_l, val_l, target_l = random_hflip([bs_l, geo_l, val_l, target_l])
            bs_u, geo_u, val_u = random_hflip([bs_u, geo_u, val_u])
            bs_d, geo_d = random_hflip([bs_d, geo_d])

            bsz = bs_l.shape[0]

            # 1. Detached teacher posteriors & bathymetry-assisted decoder features
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                acoust_u_logits = acoust_ema(normalize_3ch(bs_u))
                acoust_d_logits = acoust_ema(normalize_3ch(bs_d))
                if priv_teacher is not None:
                    priv_l_inp = normalize_3ch(compose_privileged_3ch(bs_l, geo_l))
                    priv_u_inp = normalize_3ch(compose_privileged_3ch(bs_u, geo_u))
                    priv_d_inp = normalize_3ch(compose_privileged_3ch(bs_d, geo_d))
                    _, priv_l_feat = forward_with_features(priv_teacher, priv_l_inp, args.arch)
                    priv_u_logits, priv_u_feat = forward_with_features(priv_teacher, priv_u_inp, args.arch)
                    priv_d_logits, _ = forward_with_features(priv_teacher, priv_d_inp, args.arch)
                else:
                    priv_l_feat = None
                    priv_u_logits = None
                    priv_u_feat = None
                    priv_d_logits = None

            q_u, w_u, h_mean, kl_mean = variational_cross_modal_posterior(
                acoust_u_logits, priv_u_logits, cur_alpha, args.priv_temp, args.acoust_temp, args.tau_w, cur_kappa,
                disable_entropy_weight=args.disable_entropy_weight,
            )
            q_d, w_d, _, _ = variational_cross_modal_posterior(
                acoust_d_logits, priv_d_logits, cur_alpha, args.priv_temp, args.acoust_temp, args.tau_w, cur_kappa,
                disable_entropy_weight=args.disable_entropy_weight,
            )

            # 2. Dual strong CutMix perturbations on 1-channel backscatter
            m1 = cutmix_mask(bsz, bs_u.shape[2], bs_u.shape[3], device)
            m2 = cutmix_mask(bsz, bs_u.shape[2], bs_u.shape[3], device)
            s1_img, s1_q, s1_w = apply_cutmix_group(m1, [jitter_backscatter(bs_u), q_u, w_u], [jitter_backscatter(bs_d), q_d, w_d])
            s2_img, s2_q, s2_w = apply_cutmix_group(m2, [jitter_backscatter(bs_u), q_u, w_u], [jitter_backscatter(bs_d), q_d, w_d])

            # 3. Student forward & losses
            student.train()
            if aux_heads is not None:
                aux_heads.train()
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                if args.arch == "resnet50":
                    combined_w = normalize_3ch(torch.cat([bs_l, bs_u], dim=0))
                    (main_logits, fp_logits), weak_feat = forward_with_features(student, combined_w, args.arch, need_fp=True)
                    lbl_logits, _ = main_logits.split([bsz, bsz], dim=0)
                    u_fp_logits = fp_logits[bsz:]
                    lbl_feat, u_feat = weak_feat.split([bsz, bsz], dim=0)

                    s1_logits, s2_logits = student(normalize_3ch(torch.cat([s1_img, s2_img], dim=0))).chunk(2, dim=0)

                    sup = F.cross_entropy(lbl_logits.float(), target_l)
                    l1 = soft_distill_loss(s1_logits, s1_q, s1_w)
                    l2 = soft_distill_loss(s2_logits, s2_q, s2_w)
                    lfp = soft_distill_loss(u_fp_logits, q_u, w_u)
                    unsup = 0.25 * l1 + 0.25 * l2 + 0.5 * lfp
                else:
                    lbl_logits, lbl_feat = forward_with_features(student, normalize_3ch(bs_l), args.arch)
                    _, u_feat = forward_with_features(student, normalize_3ch(bs_u), args.arch)
                    s1_logits, s2_logits = student(normalize_3ch(torch.cat([s1_img, s2_img], dim=0)), comp_drop=True).chunk(2, dim=0)

                    sup = F.cross_entropy(lbl_logits.float(), target_l)
                    l1 = soft_distill_loss(s1_logits, s1_q, s1_w)
                    l2 = soft_distill_loss(s2_logits, s2_q, s2_w)
                    unsup = 0.5 * (l1 + l2)

                l_feat = sup.new_zeros(())
                if args.lambda_feat > 0 and priv_teacher is not None:
                    l_feat = 0.5 * (
                        feature_distill_loss(lbl_feat, priv_l_feat, aux_heads)
                        + feature_distill_loss(u_feat, priv_u_feat, aux_heads)
                    )

                l_geo = sup.new_zeros(())
                if args.lambda_geo > 0:
                    l_geo = 0.5 * (
                        geometry_aux_loss(lbl_feat, geo_l, val_l, aux_heads)
                        + geometry_aux_loss(u_feat, geo_u, val_u, aux_heads)
                    )

                loss = 0.5 * (sup + args.lambda_unsup * unsup) + args.lambda_feat * l_feat + args.lambda_geo * l_geo

            loss.backward()
            optimizer.step()
            update_ema(student, acoust_ema, step)

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = time.perf_counter() - started
                writer.writerow(
                    [
                        step,
                        f"{loss.item():.5f}",
                        f"{sup.item():.5f}",
                        f"{unsup.item():.5f}",
                        f"{l_feat.item():.5f}",
                        f"{l_geo.item():.5f}",
                        f"{w_u.mean().item():.4f}",
                        f"{h_mean.item():.4f}",
                        f"{kl_mean.item():.5f}",
                        f"{elapsed:.1f}",
                    ]
                )
                f.flush()
                print(
                    f"[{args.output.name}] step {step}/{args.steps} "
                    f"loss={loss.item():.4f} sup={sup.item():.4f} unsup={unsup.item():.4f} "
                    f"feat={l_feat.item():.4f} geo={l_geo.item():.4f} "
                    f"w={w_u.mean().item():.3f} kl={kl_mean.item():.4f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    # Save ONLY bare backscatter-only deployment weights (auxiliary heads discarded)
    torch.save(student.state_dict(), args.output / "model.pt")
    torch.save(acoust_ema.state_dict(), args.output / "ema_student.pt")

    student_metrics = evaluate_model(student, data, device, input_mode="single_channel", split="test")
    ema_metrics = evaluate_model(acoust_ema, data, device, input_mode="single_channel", split="test")
    summary = {
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "student_test": student_metrics,
        "ema_student_test": ema_metrics,
    }
    if "val" in data.indices and data.indices["val"]:
        summary["student_val"] = evaluate_model(student, data, device, input_mode="single_channel", split="val")
        summary["ema_student_val"] = evaluate_model(acoust_ema, data, device, input_mode="single_channel", split="val")
    (args.output / "test_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"DONE [{args.output.name}] "
        f"student(1ch) mIoU={student_metrics['miou_pct']:.2f}% OA={student_metrics['oa_pct']:.2f}% "
        f"ECE={student_metrics['ece_pct']:.2f}% Err95={student_metrics['wrong_ge95_pct']:.2f}% BE3={student_metrics['be3_pct']:.2f}% | "
        f"ema(1ch) mIoU={ema_metrics['miou_pct']:.2f}% OA={ema_metrics['oa_pct']:.2f}% ECE={ema_metrics['ece_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
