"""Aggregate 3-fold 2-km spatial-block CV results (uncalibrated + val-fitted TS + entropy-ranked AURC).

Expects runs organized under `--runs-dir` following the standard naming convention produced by
`scripts/run_bathymatch_examples.sh` (or custom fold layout via `--manifest-json`).

Example:
    python scripts/summarize_block_3fold.py \
        --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
        --splits-dir splits --runs-dir runs/block_cv \
        --output runs/block_cv/spatial_block_3fold_summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bathymatch.data import PrivilegedTileData, bs_to_float, compose_privileged_3ch, normalize_3ch
from bathymatch.eval_metrics import UnifiedMetricAccumulator, compute_aurc
from bathymatch.models import build_backbone_model


def default_folds_spec(splits_dir: Path, runs_dir: Path):
    return {
        "fold1": {
            "split": splits_dir / "region1_spatial_block_fold1_r05.json",
            "models": {
                "UniMatch (1-ch)": ("single_channel", runs_dir / "fold1_r05_unimatch_1ch_s42/ema_teacher.pt"),
                "LUPI-KD (3ch->1ch)": ("single_channel", runs_dir / "fold1_r05_lupi_kd_s42/ema_student.pt"),
                "BathyMatch (k=0.25)": ("single_channel", runs_dir / "fold1_r05_bathymatch_k025_s42/ema_student.pt"),
                "BathyMatch (k=0.50)": ("single_channel", runs_dir / "fold1_r05_bathymatch_k050_s42/ema_student.pt"),
                "3-ch Teacher (ref)": ("privileged_3ch", runs_dir / "fold1_r05_priv_teacher_3ch_s42/ema_teacher.pt"),
            },
        },
        "fold2": {
            "split": splits_dir / "region1_spatial_block_fold2_r05.json",
            "models": {
                "UniMatch (1-ch)": ("single_channel", runs_dir / "fold2_r05_unimatch_1ch_s42/ema_teacher.pt"),
                "LUPI-KD (3ch->1ch)": ("single_channel", runs_dir / "fold2_r05_lupi_kd_s42/ema_student.pt"),
                "BathyMatch (k=0.25)": ("single_channel", runs_dir / "fold2_r05_bathymatch_k025_s42/ema_student.pt"),
                "BathyMatch (k=0.50)": ("single_channel", runs_dir / "fold2_r05_bathymatch_k050_s42/ema_student.pt"),
                "3-ch Teacher (ref)": ("privileged_3ch", runs_dir / "fold2_r05_priv_teacher_3ch_s42/ema_teacher.pt"),
            },
        },
        "fold3": {
            "split": splits_dir / "region1_spatial_block_fold3_r05.json",
            "models": {
                "UniMatch (1-ch)": ("single_channel", runs_dir / "fold3_r05_unimatch_1ch_s42/ema_teacher.pt"),
                "LUPI-KD (3ch->1ch)": ("single_channel", runs_dir / "fold3_r05_lupi_kd_s42/ema_student.pt"),
                "BathyMatch (k=0.25)": ("single_channel", runs_dir / "fold3_r05_bathymatch_k025_s42/ema_student.pt"),
                "BathyMatch (k=0.50)": ("single_channel", runs_dir / "fold3_r05_bathymatch_k050_s42/ema_student.pt"),
                "3-ch Teacher (ref)": ("privileged_3ch", runs_dir / "fold3_r05_priv_teacher_3ch_s42/ema_teacher.pt"),
            },
        },
    }


@torch.inference_mode()
def collect_logits(model, data: PrivilegedTileData, device, input_mode: str, split: str, batch_size: int = 16):
    selected = data.indices[split]
    model.eval()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    logits_all, labels_all = [], []
    for off in range(0, len(selected), batch_size):
        idx = selected[off : off + batch_size]
        bs = bs_to_float(torch.from_numpy(data.images[idx]), device)
        if input_mode == "privileged_3ch":
            geo = torch.stack(
                [
                    torch.from_numpy(data.depth_norm[idx]),
                    torch.from_numpy(data.slope_norm[idx]),
                    torch.from_numpy(data.relief_norm[idx]),
                ],
                dim=1,
            ).to(device=device, dtype=torch.float32)
            inp = normalize_3ch(compose_privileged_3ch(bs, geo))
        else:
            inp = normalize_3ch(bs)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = model(inp)
        logits_all.append(z.float().cpu())
        labels_all.append(torch.from_numpy(data.targets[idx]).long())
    return torch.cat(logits_all), torch.cat(labels_all)


def fit_temperature(logits, labels, device):
    z = logits.permute(0, 2, 3, 1).reshape(-1, logits.shape[1]).to(device)
    y = labels.reshape(-1).to(device)
    log_t = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def eval_logits(logits, labels, names):
    acc = UnifiedMetricAccumulator(names)
    for i in range(0, logits.shape[0], 16):
        acc.update(logits[i : i + 16], labels[i : i + 16])
    r = acc.result()
    out = {
        k: r[k]
        for k in ("miou_pct", "oa_pct", "nll", "brier", "ece_pct", "wrong_ge95_pct", "be3_pct", "iou_pct_by_class")
    }
    out.update(compute_aurc(logits, labels, stride=2, rank_by="entropy"))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate 3-fold 2-km spatial-block CV metrics and val-fitted TS")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--bathy-npz", type=Path, required=True)
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs/block_cv"))
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="resnet50")
    p.add_argument("--output", type=Path, default=Path("runs/block_cv/spatial_block_3fold_summary.json"))
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = default_folds_spec(args.splits_dir, args.runs_dir)

    per_fold = {}
    for fname, fcfg in folds.items():
        data = PrivilegedTileData(args.data, args.bathy_npz, labeled_ratio=0.5, split_json=fcfg["split"])
        per_fold[fname] = {}
        for mname, (imode, ckpt) in fcfg["models"].items():
            model = build_backbone_model(args.arch, len(data.names)).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            val_z, val_y = collect_logits(model, data, device, imode, "val")
            test_z, test_y = collect_logits(model, data, device, imode, "test")
            t_val = fit_temperature(val_z, val_y, device)
            val_m = eval_logits(val_z, val_y, data.names)
            test_raw = eval_logits(test_z, test_y, data.names)
            test_ts = eval_logits(test_z / t_val, test_y, data.names)
            per_fold[fname][mname] = {
                "val": val_m,
                "test_raw": test_raw,
                "val_fitted_T": t_val,
                "test_val_ts": test_ts,
            }
            print(
                f"[{fname}] {mname:20s} | RAW mIoU={test_raw['miou_pct']:5.2f} NLL={test_raw['nll']:.3f} "
                f"ECE={test_raw['ece_pct']:5.2f} Err95={test_raw['wrong_ge95_pct']:4.2f} BE3={test_raw['be3_pct']:5.2f} "
                f"AURC={test_raw['aurc_x1000']:5.1f} | TS(T={t_val:.2f}) NLL={test_ts['nll']:.3f} "
                f"ECE={test_ts['ece_pct']:4.2f} Err95={test_ts['wrong_ge95_pct']:4.2f}",
                flush=True,
            )

    model_names = list(folds["fold1"]["models"].keys())
    summary = {}
    print("\n=== 3-FOLD SPATIAL-BLOCK CV MEAN +/- SD (1,531 DISJOINT TEST TILES) ===")
    for mname in model_names:
        summary[mname] = {"test_raw": {}, "test_val_ts": {}, "val_fitted_T": {}}
        for sec in ("test_raw", "test_val_ts"):
            for k in ("miou_pct", "oa_pct", "nll", "brier", "ece_pct", "wrong_ge95_pct", "be3_pct", "aurc_x1000", "e_aurc_x1000"):
                vals = [per_fold[f][mname][sec][k] for f in ("fold1", "fold2", "fold3")]
                summary[mname][sec][k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "folds": vals}
        ts = [per_fold[f][mname]["val_fitted_T"] for f in ("fold1", "fold2", "fold3")]
        summary[mname]["val_fitted_T"] = {"mean": float(np.mean(ts)), "sd": float(np.std(ts, ddof=1)), "folds": ts}

        r = summary[mname]["test_raw"]
        c = summary[mname]["test_val_ts"]
        print(
            f"{mname:20s} | RAW mIoU={r['miou_pct']['mean']:5.2f}+/-{r['miou_pct']['sd']:4.2f} "
            f"NLL={r['nll']['mean']:.3f} ECE={r['ece_pct']['mean']:5.2f} Err95={r['wrong_ge95_pct']['mean']:4.2f} "
            f"BE3={r['be3_pct']['mean']:5.2f} AURC={r['aurc_x1000']['mean']:5.1f} | "
            f"TS NLL={c['nll']['mean']:.3f} ECE={c['ece_pct']['mean']:4.2f} Err95={c['wrong_ge95_pct']['mean']:4.2f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"per_fold": per_fold, "summary_3fold": summary}, indent=2) + "\n")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
