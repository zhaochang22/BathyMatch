"""Train Cross-Modal Distillation Baselines (3-Ch Bathymetry-Assisted Teacher -> 1-Ch Student).

All baselines share the exact same fixed Stage-0 teacher, student backbone, data splits,
seed, optimizer, CutMix/FP augmentations, EMA decay, and single-channel evaluation protocol
as BathyMatch (`bathymatch.train_student`).

Supported methods (`--method`):
  1. hard_kd               : Hard-label teacher distillation (Hard-KD, tau=0.95).
  2. lupi_kd               : Uniform soft knowledge distillation (LUPI-KD, T=2.0).
  3. cwd                   : 1-Ch UniMatch + Channel-Wise Distillation (Shu et al., ICCV 2021).
  4. feature_hallucination : 1-Ch UniMatch + cross-modal decoder feature synthesis and terrain regression.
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
from bathymatch.train_student import (
    build_optimizer,
    feature_distill_loss,
    geometry_aux_loss,
    seed_all,
    update_ema,
)
from bathymatch.train_teacher import resolve_weights


def hard_kd_loss(logits, pseudo_labels, conf_mask, label_smoothing: float = 0.0):
    per_pix = F.cross_entropy(logits.float(), pseudo_labels.long(), reduction="none", label_smoothing=label_smoothing)
    return (per_pix * conf_mask.float()).mean()


def hinton_kd_loss(student_logits, teacher_probs_t, temp: float):
    """Standard Hinton (2015) / LUPI-KD soft KL divergence: T^2 * KL(p_T(T) || p_S(T))."""
    log_ps = F.log_softmax(student_logits.float() / temp, dim=1)
    pt = teacher_probs_t.detach().float().clamp_min(1e-8)
    kl = (pt * (pt.log() - log_ps)).sum(dim=1).mean()
    return (temp * temp) * kl


def cwd_spatial_kl(student_map, teacher_map, temp: float = 4.0):
    """Channel-Wise Knowledge Distillation (Shu et al., ICCV 2021)."""
    s = student_map.float()
    t = teacher_map.detach().float()
    if s.shape[-2:] != t.shape[-2:]:
        s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=True)
    b, c = s.shape[:2]
    s_flat = s.reshape(b, c, -1) / temp
    t_flat = t.reshape(b, c, -1) / temp
    log_ps = F.log_softmax(s_flat, dim=-1)
    pt = F.softmax(t_flat, dim=-1)
    log_pt = F.log_softmax(t_flat, dim=-1)
    kl = (pt * (log_pt - log_ps)).sum(dim=-1).mean()
    return (temp * temp) * kl


def parse_args():
    p = argparse.ArgumentParser(description="Train Cross-Modal Distillation Baselines (Hard-KD, LUPI-KD, CWD)")
    p.add_argument("--method", choices=("hard_kd", "lupi_kd", "cwd", "feature_hallucination"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--bathy-npz", type=Path, required=True)
    p.add_argument("--teacher-ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="resnet50")
    p.add_argument("--weights", type=str, default=None, help="Path to pretrained backbone weights, 'imagenet', or 'none'")
    p.add_argument("--labeled-ratio", type=float, choices=RATIOS, default=0.5)
    p.add_argument("--split-json", type=Path, default=None)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--conf-thresh", type=float, default=0.95)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--cwd-temp", type=float, default=4.0)
    p.add_argument("--cwd-logit-weight", type=float, default=1.0)
    p.add_argument("--cwd-feat-weight", type=float, default=1.0)
    p.add_argument("--lambda-feat", type=float, default=0.5)
    p.add_argument("--lambda-geo", type=float, default=0.5)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--log-every", type=int, default=2000)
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

    priv_teacher = build_backbone_model(args.arch, len(data.names), weights=None).to(device)
    priv_teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True), strict=True)
    priv_teacher.requires_grad_(False)
    priv_teacher.eval()

    need_aux = args.method in ("cwd", "feature_hallucination")
    aux_heads = PrivilegedAuxHeads(feature_dim_for(args.arch), geo_channels=3).to(device) if need_aux else None

    optimizer = build_optimizer(student, aux_heads, args.arch, args.lr)

    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "module": "bathymatch.train_distill_baselines",
        "method": args.method,
        "data": str(args.data),
        "bathy_npz": str(args.bathy_npz),
        "teacher_ckpt": str(args.teacher_ckpt),
        "arch": args.arch,
        "input_mode": "single_channel",
        "labeled_ratio": args.labeled_ratio,
        "split_json": None if args.split_json is None else str(args.split_json),
        "label_smoothing": args.label_smoothing,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "conf_thresh": args.conf_thresh,
        "kd_temp": args.kd_temp,
        "cwd_temp": args.cwd_temp,
        "cwd_logit_weight": args.cwd_logit_weight,
        "cwd_feat_weight": args.cwd_feat_weight,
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
        writer.writerow(["step", "loss", "sup", "unsup", "aux1", "aux2", "mask_frac", "elapsed_s"])

        for iteration in range(args.steps):
            step = iteration + 1
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * (1.0 - iteration / args.steps) ** 0.9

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
            m1 = cutmix_mask(bsz, bs_u.shape[2], bs_u.shape[3], device)
            m2 = cutmix_mask(bsz, bs_u.shape[2], bs_u.shape[3], device)

            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                priv_l_inp = normalize_3ch(compose_privileged_3ch(bs_l, geo_l))
                priv_u_inp = normalize_3ch(compose_privileged_3ch(bs_u, geo_u))
                priv_l_logits, priv_l_feat = forward_with_features(priv_teacher, priv_l_inp, args.arch)
                priv_u_logits, priv_u_feat = forward_with_features(priv_teacher, priv_u_inp, args.arch)

                if args.method in ("hard_kd", "lupi_kd"):
                    priv_d_inp = normalize_3ch(compose_privileged_3ch(bs_d, geo_d))
                    priv_d_logits, _ = forward_with_features(priv_teacher, priv_d_inp, args.arch)
                else:
                    student.eval()
                    u_w_logits = student(normalize_3ch(bs_u))
                    d_w_logits = student(normalize_3ch(bs_d))

            mask_frac = 1.0
            if args.method == "hard_kd":
                pu = F.softmax(priv_u_logits.float(), dim=1)
                pd = F.softmax(priv_d_logits.float(), dim=1)
                cu, yu = pu.max(dim=1)
                cd, yd = pd.max(dim=1)
                mu = (cu >= args.conf_thresh).float()
                md = (cd >= args.conf_thresh).float()
                mask_frac = mu.mean().item()
                s1_img, s1_y, s1_m = apply_cutmix_group(m1, [jitter_backscatter(bs_u), yu, mu], [jitter_backscatter(bs_d), yd, md])
                s2_img, s2_y, s2_m = apply_cutmix_group(m2, [jitter_backscatter(bs_u), yu, mu], [jitter_backscatter(bs_d), yd, md])
            elif args.method == "lupi_kd":
                ql = F.softmax(priv_l_logits.float() / args.kd_temp, dim=1)
                qu = F.softmax(priv_u_logits.float() / args.kd_temp, dim=1)
                qd = F.softmax(priv_d_logits.float() / args.kd_temp, dim=1)
                s1_img, s1_q = apply_cutmix_group(m1, [jitter_backscatter(bs_u), qu], [jitter_backscatter(bs_d), qd])
                s2_img, s2_q = apply_cutmix_group(m2, [jitter_backscatter(bs_u), qu], [jitter_backscatter(bs_d), qd])
            else:
                pu = F.softmax(u_w_logits.float(), dim=1)
                pd = F.softmax(d_w_logits.float(), dim=1)
                cu, yu = pu.max(dim=1)
                cd, yd = pd.max(dim=1)
                mu = (cu >= args.conf_thresh).float()
                md = (cd >= args.conf_thresh).float()
                mask_frac = mu.mean().item()
                s1_img, s1_y, s1_m = apply_cutmix_group(m1, [jitter_backscatter(bs_u), yu, mu], [jitter_backscatter(bs_d), yd, md])
                s2_img, s2_y, s2_m = apply_cutmix_group(m2, [jitter_backscatter(bs_u), yu, mu], [jitter_backscatter(bs_d), yd, md])

            student.train()
            if aux_heads is not None:
                aux_heads.train()
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                combined_w = normalize_3ch(torch.cat([bs_l, bs_u], dim=0))
                (main_logits, fp_logits), weak_feat = forward_with_features(student, combined_w, args.arch, need_fp=True)
                lbl_logits, u_main_logits = main_logits.split([bsz, bsz], dim=0)
                u_fp_logits = fp_logits[bsz:]
                lbl_feat, u_feat = weak_feat.split([bsz, bsz], dim=0)

                s1_logits, s2_logits = student(normalize_3ch(torch.cat([s1_img, s2_img], dim=0))).chunk(2, dim=0)

                sup = F.cross_entropy(lbl_logits.float(), target_l, label_smoothing=args.label_smoothing)
                aux1 = sup.new_zeros(())
                aux2 = sup.new_zeros(())

                if args.method == "hard_kd":
                    l1 = hard_kd_loss(s1_logits, s1_y, s1_m, args.label_smoothing)
                    l2 = hard_kd_loss(s2_logits, s2_y, s2_m, args.label_smoothing)
                    lfp = hard_kd_loss(u_fp_logits, yu, mu, args.label_smoothing)
                    unsup = 0.25 * l1 + 0.25 * l2 + 0.5 * lfp
                    loss = 0.5 * (sup + unsup)

                elif args.method == "lupi_kd":
                    kd_l = hinton_kd_loss(lbl_logits, ql, args.kd_temp)
                    kd_1 = hinton_kd_loss(s1_logits, s1_q, args.kd_temp)
                    kd_2 = hinton_kd_loss(s2_logits, s2_q, args.kd_temp)
                    kd_fp = hinton_kd_loss(u_fp_logits, qu, args.kd_temp)
                    unsup = 0.25 * kd_1 + 0.25 * kd_2 + 0.5 * kd_fp
                    aux1 = kd_l
                    loss = 0.5 * (0.5 * sup + 0.5 * kd_l + unsup)

                elif args.method == "cwd":
                    l1 = hard_kd_loss(s1_logits, s1_y, s1_m)
                    l2 = hard_kd_loss(s2_logits, s2_y, s2_m)
                    lfp = hard_kd_loss(u_fp_logits, yu, mu)
                    unsup = 0.25 * l1 + 0.25 * l2 + 0.5 * lfp

                    cwd_logit = 0.5 * (
                        cwd_spatial_kl(lbl_logits, priv_l_logits, args.cwd_temp)
                        + cwd_spatial_kl(u_main_logits, priv_u_logits, args.cwd_temp)
                    )
                    cwd_feat = 0.5 * (
                        cwd_spatial_kl(aux_heads.project_features(lbl_feat.float()), priv_l_feat, args.cwd_temp)
                        + cwd_spatial_kl(aux_heads.project_features(u_feat.float()), priv_u_feat, args.cwd_temp)
                    )
                    aux1 = cwd_logit
                    aux2 = cwd_feat
                    loss = 0.5 * (sup + unsup) + args.cwd_logit_weight * cwd_logit + args.cwd_feat_weight * cwd_feat

                elif args.method == "feature_hallucination":
                    l1 = hard_kd_loss(s1_logits, s1_y, s1_m)
                    l2 = hard_kd_loss(s2_logits, s2_y, s2_m)
                    lfp = hard_kd_loss(u_fp_logits, yu, mu)
                    unsup = 0.25 * l1 + 0.25 * l2 + 0.5 * lfp

                    l_feat = 0.5 * (
                        feature_distill_loss(lbl_feat, priv_l_feat, aux_heads)
                        + feature_distill_loss(u_feat, priv_u_feat, aux_heads)
                    )
                    l_geo = 0.5 * (
                        geometry_aux_loss(lbl_feat, geo_l, val_l, aux_heads)
                        + geometry_aux_loss(u_feat, geo_u, val_u, aux_heads)
                    )
                    aux1 = l_feat
                    aux2 = l_geo
                    loss = 0.5 * (sup + unsup) + args.lambda_feat * l_feat + args.lambda_geo * l_geo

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
                        f"{aux1.item():.5f}",
                        f"{aux2.item():.5f}",
                        f"{mask_frac:.4f}",
                        f"{elapsed:.1f}",
                    ]
                )
                f.flush()
                print(
                    f"[{args.output.name}] step {step}/{args.steps} "
                    f"loss={loss.item():.4f} sup={sup.item():.4f} unsup={unsup.item():.4f} "
                    f"aux1={aux1.item():.4f} aux2={aux2.item():.4f} mask={mask_frac:.3f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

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
        f"student(1ch) mIoU={student_metrics['miou_pct']:.2f}% OA={student_metrics['oa_pct']:.2f}% ECE={student_metrics['ece_pct']:.2f}% "
        f"Err95={student_metrics['wrong_ge95_pct']:.2f}% BE3={student_metrics['be3_pct']:.2f}% | "
        f"ema(1ch) mIoU={ema_metrics['miou_pct']:.2f}% OA={ema_metrics['oa_pct']:.2f}% ECE={ema_metrics['ece_pct']:.2f}% "
        f"Err95={ema_metrics['wrong_ge95_pct']:.2f}% BE3={ema_metrics['be3_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
