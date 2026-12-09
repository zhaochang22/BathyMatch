"""BathyMatch: Bathymetry-Guided Semi-Supervised Seabed Substrate Mapping and Uncertainty Calibration."""

__version__ = "1.0.0"

from bathymatch.data import PrivilegedTileData, RATIOS
from bathymatch.eval_metrics import UnifiedMetricAccumulator, compute_aurc, evaluate_model
from bathymatch.models import (
    DeepLabV3Plus,
    DINOv2SmallDPT,
    PrivilegedAuxHeads,
    build_backbone_model,
    feature_dim_for,
    forward_with_features,
    parameter_counts,
)

__all__ = [
    "__version__",
    "RATIOS",
    "PrivilegedTileData",
    "UnifiedMetricAccumulator",
    "compute_aurc",
    "evaluate_model",
    "DeepLabV3Plus",
    "DINOv2SmallDPT",
    "PrivilegedAuxHeads",
    "build_backbone_model",
    "feature_dim_for",
    "forward_with_features",
    "parameter_counts",
]
