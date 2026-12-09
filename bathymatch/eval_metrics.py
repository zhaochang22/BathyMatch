"""Unified evaluation metrics for seabed substrate mapping, boundary fidelity, and calibration."""

import numpy as np
import torch
from torch.nn import functional as F

from bathymatch.data import PrivilegedTileData, bs_to_float, compose_privileged_3ch, normalize_3ch
from bathymatch.models import parameter_counts


def boundary_bands(labels):
    """Compute morphological boundary-buffer masks at radii 1, 3, 5 pixels and interior (>5 px)."""
    boundary = torch.zeros_like(labels, dtype=torch.bool)
    horizontal = labels[:, :, 1:] != labels[:, :, :-1]
    vertical = labels[:, 1:, :] != labels[:, :-1, :]
    boundary[:, :, 1:] |= horizontal
    boundary[:, :, :-1] |= horizontal
    boundary[:, 1:, :] |= vertical
    boundary[:, :-1, :] |= vertical
    bands = {}
    for radius in (1, 3, 5):
        offsets = torch.arange(-radius, radius + 1, device=labels.device)
        disk = (offsets[:, None].square() + offsets[None, :].square() <= radius ** 2).float()[None, None]
        bands[f"le{radius}"] = F.conv2d(boundary[:, None].float(), disk, padding=radius)[:, 0] > 0.5
    bands["interior_gt5"] = ~bands["le5"]
    return bands, horizontal.sum() + vertical.sum()


def compute_aurc(logits, labels, stride: int = 2, rank_by: str = "entropy"):
    """Compute selective-prediction AURC (x1000) and excess E-AURC (x1000).

    Args:
        logits: Tensor [N, C, H, W] of float class logits.
        labels: Tensor [N, H, W] of integer ground-truth class IDs.
        stride: Spatial subsampling stride (1 = all pixels, 2 = 4x subsampled grid).
        rank_by: 'entropy' (ascending Shannon entropy) or 'confidence' (descending max-softmax).
    """
    z = logits[:, :, ::stride, ::stride].float()
    y = labels[:, ::stride, ::stride].long()
    log_probs = F.log_softmax(z, dim=1)
    probs = log_probs.exp()
    conf, pred = probs.max(dim=1)
    err = (pred != y).reshape(-1).cpu().numpy().astype(np.float64)
    if rank_by == "entropy":
        score = -(probs * log_probs).sum(dim=1).reshape(-1).cpu().numpy()
        order = np.argsort(score)
    elif rank_by == "confidence":
        score = conf.reshape(-1).cpu().numpy()
        order = np.argsort(-score)
    else:
        raise ValueError(f"Unsupported rank_by: {rank_by}")
    err_sorted = err[order]
    n = len(err_sorted)
    cum_err = np.cumsum(err_sorted)
    risks = cum_err / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(risks.mean())
    base_err = float(err_sorted.mean())
    opt_aurc = base_err + (1.0 - base_err) * np.log(max(1.0 - base_err, 1e-12))
    return {"aurc_x1000": aurc * 1000.0, "e_aurc_x1000": (aurc - opt_aurc) * 1000.0}


class UnifiedMetricAccumulator:
    """Unified evaluation protocol: BF16 forward, FP32 softmax, mIoU, OA, 20-bin ECE, NLL, Brier, BE1/3/5."""

    def __init__(self, names):
        self.names = list(names)
        self.num_classes = len(self.names)
        self.matrix = torch.zeros(self.num_classes, self.num_classes, dtype=torch.int64)
        self.bins = torch.zeros(20, 3, dtype=torch.float64)
        self.confidence_sum = 0.0
        self.nll_sum = 0.0
        self.brier_sum = 0.0
        self.wrong_high = 0
        self.edges = [0, 0]
        self.bands = {name: [0, 0] for name in ("le1", "le3", "le5", "interior_gt5")}

    def update(self, logits, actual):
        logits = logits.detach().float().cpu()
        actual = actual.detach().long().cpu()
        if logits.shape[0] != actual.shape[0] or logits.shape[-2:] != actual.shape[-2:]:
            raise ValueError("Prediction and target geometry differ")
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite evaluation logits")
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        confidence, predicted = probs.max(dim=1)
        correct = predicted == actual

        nll = F.nll_loss(log_probs, actual, reduction="sum").item()
        one_hot = F.one_hot(actual, self.num_classes).permute(0, 3, 1, 2).float()
        brier = (probs - one_hot).square().sum().item()

        c = self.num_classes
        self.matrix += torch.bincount(
            (actual * c + predicted).flatten(), minlength=c * c
        ).reshape(c, c)
        self.confidence_sum += confidence.double().sum().item()
        self.nll_sum += nll
        self.brier_sum += brier
        self.wrong_high += int(((confidence >= 0.95) & ~correct).sum())

        bin_ids = (confidence * 20).long().clamp_max(19).flatten()
        self.bins[:, 0] += torch.bincount(bin_ids, minlength=20)
        self.bins[:, 1] += torch.bincount(bin_ids, weights=confidence.double().flatten(), minlength=20)
        self.bins[:, 2] += torch.bincount(bin_ids, weights=correct.double().flatten(), minlength=20)

        bands, actual_edges = boundary_bands(actual)
        _, pred_edges = boundary_bands(predicted)
        self.edges[0] += int(actual_edges)
        self.edges[1] += int(pred_edges)
        for name, mask in bands.items():
            self.bands[name][0] += int(mask.sum())
            self.bands[name][1] += int((mask & ~correct).sum())

    def result(self):
        matrix = self.matrix.numpy()
        intersection = matrix.diagonal()
        union = matrix.sum(0) + matrix.sum(1) - intersection
        iou = np.divide(intersection, union, out=np.full(self.num_classes, np.nan), where=union > 0)
        pixels = int(matrix.sum())
        if not pixels:
            raise ValueError("Cannot evaluate an empty selection")
        oa = float(intersection.sum() / pixels * 100.0)
        conf = float(self.confidence_sum / pixels * 100.0)
        ece = float((self.bins[:, 1] - self.bins[:, 2]).abs().sum() / pixels * 100.0)
        be = {
            name: counts[1] / counts[0] * 100.0 if counts[0] else None
            for name, counts in self.bands.items()
        }
        return {
            "miou_pct": float(np.nanmean(iou) * 100.0),
            "oa_pct": oa,
            "nll": float(self.nll_sum / pixels),
            "brier": float(self.brier_sum / pixels),
            "ece_pct": ece,
            "wrong_ge95_pct": float(self.wrong_high / pixels * 100.0),
            "be1_pct": be["le1"],
            "be3_pct": be["le3"],
            "be5_pct": be["le5"],
            "interior_err_pct": be["interior_gt5"],
            "confidence_pct": conf,
            "conf_minus_oa_pp": conf - oa,
            "iou_pct_by_class": {
                name: float(val * 100.0) if np.isfinite(val) else None
                for name, val in zip(self.names, iou)
            },
            "pixels": pixels,
            "confusion_matrix": matrix.tolist(),
        }


@torch.inference_mode()
def evaluate_model(
    model,
    data: PrivilegedTileData,
    device,
    input_mode: str = "single_channel",
    split: str = "test",
    batch_size: int = 8,
):
    if input_mode not in ("single_channel", "privileged_3ch"):
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    selected = data.indices[split]
    was_training = model.training
    model.eval()
    acc = UnifiedMetricAccumulator(data.names)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for offset in range(0, len(selected), batch_size):
        idx = selected[offset : offset + batch_size]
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
        labels = torch.from_numpy(data.targets[idx])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(inp)
        acc.update(logits, labels)
    model.train(was_training)
    res = acc.result()
    res.update(parameter_counts(model))
    res.update(
        {
            "input_mode": input_mode,
            "split": split,
            "tiles": len(selected),
            "precision": "bf16 forward / float32 softmax" if use_amp else "float32",
            "prediction": "raw argmax",
            "postprocessing": None,
        }
    )
    return res
