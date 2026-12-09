"""Backbone segmentation architectures and training-only auxiliary heads for BathyMatch.

Includes:
  - DeepLabV3Plus (ResNet50 backbone + ASPP decoder, self-contained via torchvision)
  - DINOv2SmallDPT (DINOv2-Small ViT encoder + self-contained DPT decoder)
  - PrivilegedAuxHeads (training-only feature projection and terrain regression heads,
    discarded completely at deployment time)
"""

import importlib
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

from bathymatch.dpt import DPTHead


def _aspp_conv(in_channels, out_channels, atrous_rate):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=atrous_rate, dilation=atrous_rate, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(True),
    )


class ASPPPooling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        pool = self.gap(x)
        return F.interpolate(pool, (h, w), mode="bilinear", align_corners=True)


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling module matching UniMatch DeepLabv3+ (MIT License)."""

    def __init__(self, in_channels, atrous_rates=(6, 12, 18)):
        super().__init__()
        out_channels = in_channels // 8
        rate1, rate2, rate3 = atrous_rates
        self.b0 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )
        self.b1 = _aspp_conv(in_channels, out_channels, rate1)
        self.b2 = _aspp_conv(in_channels, out_channels, rate2)
        self.b3 = _aspp_conv(in_channels, out_channels, rate3)
        self.b4 = ASPPPooling(in_channels, out_channels)
        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, x):
        y = torch.cat((self.b0(x), self.b1(x), self.b2(x), self.b3(x), self.b4(x)), dim=1)
        return self.project(y)


class DeepLabV3Plus(nn.Module):
    """ResNet50-DeepLabv3+ (output stride 16) with optional feature-perturbation branch."""

    def __init__(self, classes: int, weights=None):
        super().__init__()
        if isinstance(weights, str) and weights.lower() == "imagenet":
            self.backbone = resnet50(
                weights=ResNet50_Weights.IMAGENET1K_V2,
                replace_stride_with_dilation=[False, False, True],
            )
        else:
            self.backbone = resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
            if weights is not None:
                self.backbone.load_state_dict(
                    torch.load(weights, map_location="cpu", weights_only=True), strict=True
                )
        self.backbone.fc = nn.Identity()
        self.head = ASPPModule(2048, [6, 12, 18])
        self.reduce = nn.Sequential(nn.Conv2d(256, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(True))
        self.fuse = nn.Sequential(
            nn.Conv2d(304, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
        )
        self.classifier = nn.Conv2d(256, classes, 1)

    def forward(self, images, need_fp=False, return_features=False):
        backbone = self.backbone
        stem = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
        low = backbone.layer1(stem)
        high = backbone.layer4(backbone.layer3(backbone.layer2(low)))
        if need_fp:
            low = torch.cat((low, F.dropout2d(low, 0.5, training=True)))
            high = torch.cat((high, F.dropout2d(high, 0.5, training=True)))
        high = F.interpolate(self.head(high), low.shape[-2:], mode="bilinear", align_corners=True)
        features = self.fuse(torch.cat((self.reduce(low), high), dim=1))
        logits = F.interpolate(self.classifier(features), images.shape[-2:], mode="bilinear", align_corners=True)
        if need_fp:
            return logits.chunk(2)
        if return_features:
            return logits, features
        return logits


def complementary_masks(batch_size: int, channels: int, device):
    """Complementary channel dropout masks for paired strong views (UniMatch-V2)."""
    if batch_size % 2:
        raise ValueError("Complementary dropout requires paired views")
    half = batch_size // 2
    first = torch.distributions.Binomial(probs=0.5).sample((half, channels)).to(device) * 2.0
    second = 2.0 - first
    kept = torch.randperm(half)[: int(half * 0.5)].to(device)
    first[kept] = 1
    second[kept] = 1
    return torch.cat((first, second))


def _load_dinov2_small_encoder(weights=None):
    """Load DINOv2-Small (ViT-S/14) encoder.

    Resolution order:
      1. Local UniMatch-V2 repository via UNIMATCH_V2_DIR env var or ./third_party/UniMatch-V2
      2. Official Meta DINOv2 via torch.hub ('facebookresearch/dinov2', 'dinov2_vits14')
    """
    repo_root = Path(__file__).resolve().parents[1]
    candidates = []
    if os.environ.get("UNIMATCH_V2_DIR"):
        candidates.append(Path(os.environ["UNIMATCH_V2_DIR"]))
    candidates.append(repo_root / "third_party" / "UniMatch-V2")

    for cand in candidates:
        if (cand / "model" / "backbone" / "dinov2.py").is_file():
            sys.path.insert(0, str(cand))
            try:
                dinov2_mod = importlib.import_module("model.backbone.dinov2")
                encoder = dinov2_mod.DINOv2(model_name="small")
            finally:
                if sys.path and sys.path[0] == str(cand):
                    sys.path.pop(0)
            if weights is not None and not (isinstance(weights, str) and weights.lower() == "imagenet"):
                encoder.load_state_dict(
                    torch.load(weights, map_location="cpu", weights_only=True), strict=True
                )
            return encoder

    use_hub_pretrained = isinstance(weights, str) and weights.lower() in ("pretrained", "imagenet", "hub")
    try:
        encoder = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=use_hub_pretrained)
    except Exception as exc:
        raise RuntimeError(
            "Unable to load DINOv2-Small encoder. Either clone UniMatch-V2 into "
            "'third_party/UniMatch-V2' (or set UNIMATCH_V2_DIR) or allow torch.hub "
            "access to 'facebookresearch/dinov2'. See README.md for instructions."
        ) from exc

    if weights is not None and not use_hub_pretrained:
        encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return encoder


class DINOv2SmallDPT(nn.Module):
    """DINOv2-Small ViT-S/14 encoder with DPT multiscale segmentation head."""

    def __init__(self, classes: int, weights=None):
        super().__init__()
        self.backbone = _load_dinov2_small_encoder(weights=weights)
        self.head = DPTHead(
            nclass=classes,
            in_channels=self.backbone.embed_dim,
            features=64,
            out_channels=(48, 96, 192, 384),
        )

    def forward(self, images, comp_drop=False):
        original = images.shape[-2:]
        padded = tuple((extent + 13) // 14 * 14 for extent in original)
        padded_img = F.pad(images, (0, padded[1] - original[1], 0, padded[0] - original[0]), mode="replicate")
        features = self.backbone.get_intermediate_layers(padded_img, [2, 5, 8, 11])
        if comp_drop:
            masks = complementary_masks(features[0].shape[0], features[0].shape[-1], images.device)
            features = [feature * masks[:, None] for feature in features]
        logits = self.head(features, padded[0] // 14, padded[1] // 14)
        logits = F.interpolate(logits, padded, mode="bilinear", align_corners=True)
        return logits[:, :, : original[0], : original[1]]


def build_backbone_model(arch: str, classes: int, weights=None):
    if arch == "resnet50":
        return DeepLabV3Plus(classes, weights=weights)
    if arch == "dinov2_s":
        return DINOv2SmallDPT(classes, weights=weights)
    raise ValueError(f"Unsupported architecture: {arch}")


def forward_with_features(model, images, arch: str, need_fp=False, comp_drop=False):
    """Unified forward returning (logits, decoder_features) or ((logits_w, logits_fp), decoder_features)."""
    if arch == "resnet50":
        backbone = model.backbone
        stem = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
        low = backbone.layer1(stem)
        high = backbone.layer4(backbone.layer3(backbone.layer2(low)))
        if need_fp:
            low_cat = torch.cat((low, F.dropout2d(low, 0.5, training=True)), dim=0)
            high_cat = torch.cat((high, F.dropout2d(high, 0.5, training=True)), dim=0)
            aspp_cat = F.interpolate(model.head(high_cat), low_cat.shape[-2:], mode="bilinear", align_corners=True)
            feat_cat = model.fuse(torch.cat((model.reduce(low_cat), aspp_cat), dim=1))
            logits_cat = F.interpolate(model.classifier(feat_cat), images.shape[-2:], mode="bilinear", align_corners=True)
            logits_w, logits_fp = logits_cat.chunk(2, dim=0)
            feat_w, _ = feat_cat.chunk(2, dim=0)
            return (logits_w, logits_fp), feat_w
        aspp = F.interpolate(model.head(high), low.shape[-2:], mode="bilinear", align_corners=True)
        features = model.fuse(torch.cat((model.reduce(low), aspp), dim=1))
        logits = F.interpolate(model.classifier(features), images.shape[-2:], mode="bilinear", align_corners=True)
        return logits, features

    if arch == "dinov2_s":
        original = images.shape[-2:]
        padded = tuple((extent + 13) // 14 * 14 for extent in original)
        padded_img = F.pad(images, (0, padded[1] - original[1], 0, padded[0] - original[0]), mode="replicate")
        intermediates = model.backbone.get_intermediate_layers(padded_img, [2, 5, 8, 11])
        if comp_drop:
            masks = complementary_masks(intermediates[0].shape[0], intermediates[0].shape[-1], images.device)
            intermediates = [feat * masks[:, None] for feat in intermediates]
        patch_h, patch_w = padded[0] // 14, padded[1] // 14
        feat_map = model.head.decode_features(intermediates, patch_h, patch_w)
        logits = model.head.scratch.output_conv(feat_map)
        logits = F.interpolate(logits, padded, mode="bilinear", align_corners=True)
        logits = logits[:, :, : original[0], : original[1]]
        return logits, feat_map

    raise ValueError(f"Unsupported architecture: {arch}")


class PrivilegedAuxHeads(nn.Module):
    """Training-only auxiliary heads discarded completely at operational deployment."""

    def __init__(self, feature_dim: int, geo_channels: int = 3):
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_dim),
        )
        self.geo_head = nn.Sequential(
            nn.Conv2d(feature_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, geo_channels, kernel_size=1),
        )

    def project_features(self, feat):
        return self.feat_proj(feat)

    def predict_geometry(self, feat, target_hw):
        pred = self.geo_head(feat)
        if pred.shape[-2:] != target_hw:
            pred = F.interpolate(pred, size=target_hw, mode="bilinear", align_corners=True)
        return pred


def feature_dim_for(arch: str) -> int:
    if arch == "resnet50":
        return 256
    if arch == "dinov2_s":
        return 64
    raise ValueError(f"Unsupported architecture: {arch}")


def parameter_counts(model: nn.Module):
    total = sum(parameter.numel() for parameter in model.parameters())
    return {
        "params": total,
        "params_m": total / 1e6,
        "inference_params_m": total / 1e6,
    }
