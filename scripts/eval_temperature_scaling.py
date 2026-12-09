"""Evaluate uncalibrated and 5-fold out-of-fold post-hoc temperature scaling on backscatter checkpoints.

Supports evaluating a single checkpoint via CLI flags OR a batch of checkpoints via `--manifest-json`.

Single-checkpoint example:
    python scripts/eval_temperature_scaling.py \
        --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
        --ckpt runs/region1_r05_bathymatch_r50_s42/ema_student.pt \
        --arch resnet50 --labeled-ratio 0.5 --name "BathyMatch (EMA)"
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bathymatch.data import RATIOS, PrivilegedTileData, bs_to_float, normalize_3ch
from bathymatch.eval_metrics import UnifiedMetricAccumulator, compute_aurc
from bathymatch.models import build_backbone_model


def load_state(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "teacher" in state and isinstance(state["teacher"], dict):
        return state["teacher"]
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        return state["model"]
    return state


@torch.inference_mode()
def test_logits(model, data: PrivilegedTileData, device, split: str = "test", batch_size: int = 8):
    selected = data.indices[split]
    model.eval()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    logits_all, labels_all = [], []
    for off in range(0, len(selected), batch_size):
        idx = selected[off : off + batch_size]
        bs = bs_to_float(torch.from_numpy(data.images[idx]), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = model(normalize_3ch(bs))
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


def compute_metrics(logits, labels, names):
    acc = UnifiedMetricAccumulator(names)
    for i in range(0, logits.shape[0], 16):
        acc.update(logits[i : i + 16], labels[i : i + 16])
    r = acc.result()
    out = {k: r[k] for k in ("miou_pct", "oa_pct", "nll", "brier", "ece_pct", "wrong_ge95_pct", "be3_pct")}
    out.update(compute_aurc(logits, labels, stride=2, rank_by="entropy"))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="5-fold out-of-fold post-hoc temperature scaling evaluation")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--bathy-npz", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=None, help="Single checkpoint path to evaluate")
    p.add_argument("--arch", choices=("resnet50", "dinov2_s"), default="resnet50")
    p.add_argument("--labeled-ratio", type=float, choices=RATIOS, default=0.5)
    p.add_argument("--split-json", type=Path, default=None)
    p.add_argument("--name", type=str, default="BathyMatch (EMA)")
    p.add_argument(
        "--manifest-json",
        type=Path,
        default=None,
        help="Optional JSON list of {regime, labeled_ratio, arch, name, ckpt} entries",
    )
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("runs/temperature_scaling_eval.json"))
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.manifest_json is not None:
        rows = json.loads(args.manifest_json.read_text())
    elif args.ckpt is not None:
        rows = [
            {
                "regime": f"r{args.labeled_ratio}_{args.arch}",
                "labeled_ratio": args.labeled_ratio,
                "arch": args.arch,
                "name": args.name,
                "ckpt": str(args.ckpt),
            }
        ]
    else:
        raise ValueError("Provide either --ckpt or --manifest-json")

    datasets = {}
    results = []
    for entry in rows:
        ratio = float(entry.get("labeled_ratio", args.labeled_ratio))
        if ratio not in datasets:
            datasets[ratio] = PrivilegedTileData(args.data, args.bathy_npz, labeled_ratio=ratio, split_json=args.split_json)
        data = datasets[ratio]
        arch = entry["arch"]
        name = entry["name"]
        ckpt = Path(entry["ckpt"])
        regime = entry.get("regime", f"r{ratio}_{arch}")

        model = build_backbone_model(arch, len(data.names)).to(device)
        missing, unexpected = model.load_state_dict(load_state(ckpt), strict=False)
        if missing:
            raise RuntimeError(f"{name}: missing keys {missing[:5]}")
        logits, labels = test_logits(model, data, device, split="test")
        uncal = compute_metrics(logits, labels, data.names)

        n = logits.shape[0]
        rng = np.random.default_rng(args.seed)
        folds = rng.permutation(n) % args.folds
        scaled = torch.empty_like(logits)
        temps = []
        for k in range(args.folds):
            tr = torch.from_numpy(np.where(folds != k)[0])
            te = torch.from_numpy(np.where(folds == k)[0])
            t = fit_temperature(logits[tr], labels[tr], device)
            temps.append(t)
            scaled[te] = logits[te] / t
        cal = compute_metrics(scaled, labels, data.names)
        t_full = fit_temperature(logits, labels, device)

        row = {
            "regime": regime,
            "method": name,
            "checkpoint": str(ckpt),
            "uncalibrated": uncal,
            "oof_ts": cal,
            "fold_T": temps,
            "T_mean": float(np.mean(temps)),
            "T_full": t_full,
            "unexpected_keys": len(unexpected),
        }
        results.append(row)
        print(
            f"{regime:12s} {name:20s} mIoU {uncal['miou_pct']:.2f} | "
            f"NLL {uncal['nll']:.3f} ECE {uncal['ece_pct']:.2f} Err95 {uncal['wrong_ge95_pct']:.2f} | "
            f"T {np.mean(temps):.2f} | +TS NLL {cal['nll']:.3f} Brier {cal['brier']:.4f} "
            f"ECE {cal['ece_pct']:.2f} Err95 {cal['wrong_ge95_pct']:.2f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
