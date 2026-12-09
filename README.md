# BathyMatch: Bathymetry-Guided Semi-Supervised Seabed Substrate Mapping and Uncertainty Calibration From Multibeam Backscatter

Official PyTorch implementation of **BathyMatch**, a bathymetry-guided semi-supervised distillation framework for seabed substrate mapping and uncertainty calibration from multibeam echosounder (MBES) backscatter mosaics (*IEEE Transactions on Geoscience and Remote Sensing*).

> **Core Idea:** Co-registered bathymetry and seafloor slope substantially disambiguate acoustically overlapping seabed substrates, yet multimodal models that require bathymetry at deployment degrade sharply (up to 61 percentage points in mIoU) under depth offsets, sounding noise, swath voids, or coarse gridding. **BathyMatch** uses bathymetry, slope, and local Bathymetric Position Index (BPI) **solely during training** (Stages 0–1) and deploys a bare **backscatter-only** network (Stage 2) with zero additional inference parameters, zero deployment bathymetry dependency, and well-calibrated pixel uncertainty maps.

---

## Method Overview

BathyMatch separates bathymetry-assisted training from backscatter-only operational mapping across three stages:

1. **Stage 0 — Bathymetry-Assisted Multimodal Teacher (`bathymatch/train_teacher.py`):** Trains a three-channel teacher $f_\psi^{\mathrm{priv}}$ on stacked `[backscatter, depth_norm, slope_norm]` tiles under semi-supervised perturbation consistency (contrast jitter, mild sounding noise, CutMix, and feature/channel dropout), then fixes its EMA parameters $f_{\bar{\psi}}^{\mathrm{priv}}$.
2. **Stage 1 — Disagreement-Aware Acoustic–Bathymetric Distillation (`bathymatch/train_student.py`):** Trains a single-channel backscatter student $f_\theta$ (with EMA copy $f_{\bar{\theta}}$) using:
   - **Log-linear probability pooling (KL barycenter)** $Q_n^\star \propto (q_n^{\mathrm{acoust}})^{1-\alpha}(q_n^{\mathrm{priv}})^\alpha$ fusing acoustic and bathymetry-assisted posteriors.
   - **Continuous reliability weighting** $w_n^\star = \exp(-(h_n + \kappa d_n)/\tau_w)$ combining normalized entropy $h_n$ and acoustic–bathymetric KL disagreement $d_n = D_{\mathrm{KL}}(Q_n^\star \,\|\, q_n^{\mathrm{acoust}})$.
   - **Training-only auxiliary terrain supervision**: $1\times 1$ directional cosine feature alignment ($\mathcal{L}_{\mathrm{feat}}$) and dense Smooth-$\ell_1$ terrain regression ($\mathcal{L}_{\mathrm{geo}}$) predicting $[\tilde{d}, \tilde{s}, r_{\mathrm{BPI}}]$ across labeled and unlabeled tiles.
3. **Stage 2 — Operational Backscatter-Only Deployment:** Discards the teacher and auxiliary heads, retaining only $f_{\bar{\theta}}$ (`ema_student.pt`) for inference from backscatter mosaics alone (40.35M params / 5.4 ms per 256 m tile for ResNet50-DeepLabv3+; 24.79M params / 5.5 ms per tile for DINOv2-Small/DPT on RTX 4090).

---

## Repository Structure

```text
BathyMatch/
├── bathymatch/
│   ├── __init__.py                  # Package exports
│   ├── data.py                      # Split-isolated bathymetric normalization, BPI, CutMix & augmentations
│   ├── dpt.py                       # Self-contained DPT multiscale decoder
│   ├── models.py                    # ResNet50-DeepLabv3+, DINOv2-Small/DPT, training-only auxiliary heads
│   ├── eval_metrics.py              # Unified evaluator (mIoU, OA, NLL, Brier, 20-bin ECE, Err95, BE1/3/5, AURC)
│   ├── train_teacher.py             # Stage 0: 3-ch teacher or 1-ch UniMatch baseline trainer
│   ├── train_student.py             # Stage 1: BathyMatch backscatter-only student trainer
│   ├── train_distill_baselines.py   # Cross-modal distillation baselines (Hard-KD, LUPI-KD, CWD)
│   └── train_teacher_probe.py       # Ablation trainer: water depth vs. local BPI & depth-shift augmentation
├── scripts/
│   ├── build_dataset.py             # Build Region I (Morro Bay & Point Buchon) 2-m 128x128 tiles
│   ├── build_area_c.py              # Build Region II (Fort Ross & Bodega Head) 2-m 128x128 tiles
│   ├── prepare_bathy_npz.py         # Co-register USGS 2-m bathymetry zips and compute central-diff slope
│   ├── build_continuous_corridors.py# Full-corridor 2-m raster extraction & Hann-blended sliding inference
│   ├── eval_temperature_scaling.py  # 5-fold out-of-fold post-hoc temperature scaling evaluation
│   ├── compute_stratified_diagnosis.py # Slope- and depth-stratified OA and 20-bin ECE diagnosis
│   ├── summarize_block_3fold.py     # 3-fold 2-km spatial-block CV + val-fitted TS + AURC aggregator
│   ├── summarize_all.py             # Summary table generator across completed run directories
│   └── run_bathymatch_examples.sh   # Portable end-to-end training script covering all core regimes
├── splits/
│   ├── README.md                    # Documentation of standard and 3-fold 2-km spatial-block splits
│   ├── region1_tiles.csv            # Exact Region I 2,643 tile coordinates, splits, and label ranks
│   ├── region1_metadata.json        # Region I class definitions, grid geometry, and input SHA-256 hashes
│   ├── region2_tiles.csv            # Exact Region II 3,061 tile coordinates, splits, and label ranks
│   ├── region2_metadata.json        # Region II class definitions, grid geometry, and input SHA-256 hashes
│   └── region1_spatial_block_fold{1,2,3}_r*.json # Exact 3-fold 2-km spatial-block CV split manifests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Public Data Access & Preparation

All experiments use publicly available 2-m multibeam backscatter, bathymetry, and 1:24,000 surficial geology archives from the **U.S. Geological Survey (USGS) California Seafloor Mapping Program (CSMP) Data Series 781**:

- **DOI:** [https://doi.org/10.3133/ds781](https://doi.org/10.3133/ds781)
- **Catalog Portal:** [https://pubs.usgs.gov/ds/781/](https://pubs.usgs.gov/ds/781/)

### 1. Download Raw USGS CSMP Archives

Place the downloaded USGS `.zip` packages under `data/raw/` with the following directory structure:

- **Region I — Central California Shelf (Morro Bay & Point Buchon; 236.4 km², 2,643 tiles, depths 3–116 m):**
  - `data/raw/morro_bay/{Backscatter,Bathymetry,CMECS}_OffshoreMorroBay.zip`
  - `data/raw/point_buchon/{Backscatter,Bathymetry,CMECS}_OffshorePointBuchon.zip`
- **Region II — Northern California Shelf (Fort Ross & Bodega Head; 246.4 km², 3,061 tiles, depths 4–88 m):**
  - `data/raw/fort_ross/{BackscatterA_8101,BackscatterB_7125,BackscatterC_Swath,Bathymetry,Geology}_OffshoreFortRoss.zip`
  - `data/raw/bodega_head/{BackscatterA_8101,BackscatterB_7125,BackscatterC_Swath,Bathymetry,Geology}_OffshoreBodegaHead.zip`

Exact input archive SHA-256 checksums are recorded in [`splits/region1_metadata.json`](splits/region1_metadata.json) and [`splits/region2_metadata.json`](splits/region2_metadata.json).

### 2. Build Tile Datasets & Co-Registered Bathymetry/Slope NPZs

Data construction uses Python GDAL/OGR bindings (`osgeo.gdal`, `osgeo.ogr`, `osgeo.osr`):

```bash
# Region I (Central California Shelf: 2,643 tiles -> 2,114 train / 529 test)
python3 scripts/build_dataset.py A data/region1 --raw-dir data/raw --seed 42
python3 scripts/prepare_bathy_npz.py \
  --data-dir data/region1 \
  --bathy-zips data/raw/morro_bay/Bathymetry_OffshoreMorroBay.zip \
               data/raw/point_buchon/Bathymetry_OffshorePointBuchon.zip \
  --output data/region1/bathy_slope.npz

# Region II (Northern California Shelf: 3,061 tiles -> 2,449 train / 612 test)
python3 scripts/build_area_c.py --raw-dir data/raw --output data/region2 --seed 42
python3 scripts/prepare_bathy_npz.py \
  --data-dir data/region2 \
  --bathy-zips data/raw/fort_ross/Bathymetry_OffshoreFortRoss.zip \
               data/raw/bodega_head/Bathymetry_OffshoreBodegaHead.zip \
  --output data/region2/bathy_slope.npz
```

All tile-level splits and 3-fold 2-km spatial-block indices are shipped in [`splits/`](splits/README.md).

---

## Environment Setup

Verified with Python 3.10+, CUDA 12.1, PyTorch 2.1.1, and torchvision 0.16.1 on a single NVIDIA RTX 4090 GPU:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

- **GDAL (data preparation only):** `scripts/build_dataset.py`, `scripts/build_area_c.py`, `scripts/prepare_bathy_npz.py`, and `scripts/build_continuous_corridors.py --stage extract` require system or conda GDAL (`sudo apt install python3-gdal` or `conda install -c conda-forge gdal`). Model training and evaluation require only PyTorch, torchvision, and NumPy.
- **Pretrained Backbone Weights:**
  - **ResNet50-DeepLabv3+:** Automatically loads torchvision `ResNet50_Weights.IMAGENET1K_V2` (`resnet50-11ad3fa6.pth`), or pass a local file via `--weights /path/to/resnet50-11ad3fa6.pth`.
  - **DINOv2-Small/DPT:** Automatically loads Meta's official `dinov2_vits14` encoder via `torch.hub` (weights URL: `https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth`), or optionally uses a local [UniMatch-V2](https://github.com/LiheYoung/UniMatch-V2) checkout via `UNIMATCH_V2_DIR=/path/to/UniMatch-V2` (or `./third_party/UniMatch-V2`) and `--weights data/pretrained/dinov2_small.pth`.

---

## Reproducing Paper Experiments

All training commands below run cleanly from the repository root via `python -m bathymatch.<module>` (see also [`scripts/run_bathymatch_examples.sh`](scripts/run_bathymatch_examples.sh)).

### 1. Region I — ResNet50-DeepLabv3+ (1/2, 1/5, or 1/10 Labeled Fraction)

```bash
# Stage 0: Train 3-channel bathymetry-assisted teacher
python -m bathymatch.train_teacher \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --output runs/region1_r05_teacher_r50_s42 \
  --arch resnet50 --input-mode privileged_3ch \
  --labeled-ratio 0.5 --steps 20000 --seed 42

# Stage 1: Train backscatter-only BathyMatch student (repeat for --seed 42, 43, 44 and --labeled-ratio 0.5, 0.2, 0.1)
python -m bathymatch.train_student \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --teacher-ckpt runs/region1_r05_teacher_r50_s42/ema_teacher.pt \
  --output runs/region1_r05_bathymatch_r50_s42 \
  --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42 \
  --alpha 0.70 --priv-temp 1.5 --acoust-temp 1.0 --tau-w 0.50 --kappa 0.50 \
  --lambda-feat 0.5 --lambda-geo 0.5
```

### 2. Region I — DINOv2-Small/DPT

```bash
# Stage 0: DINOv2-Small/DPT 3-channel teacher
python -m bathymatch.train_teacher \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --output runs/region1_r05_teacher_dinov2_s42 \
  --arch dinov2_s --input-mode privileged_3ch \
  --labeled-ratio 0.5 --steps 20000 --seed 42

# Stage 1: DINOv2-Small/DPT backscatter-only BathyMatch student
python -m bathymatch.train_student \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --teacher-ckpt runs/region1_r05_teacher_dinov2_s42/ema_teacher.pt \
  --output runs/region1_r05_bathymatch_dinov2_s42 \
  --arch dinov2_s --labeled-ratio 0.5 --steps 20000 --seed 42 \
  --alpha 0.70 --priv-temp 1.5 --tau-w 0.50 --kappa 0.50 \
  --lambda-feat 0.5 --lambda-geo 0.5
```

### 3. Region II — Northern California Shelf (Fort Ross & Bodega Head)

```bash
python -m bathymatch.train_teacher \
  --data data/region2 --bathy-npz data/region2/bathy_slope.npz \
  --output runs/region2_r05_teacher_dinov2_s42 \
  --arch dinov2_s --input-mode privileged_3ch --labeled-ratio 0.5 --steps 20000 --seed 42

python -m bathymatch.train_student \
  --data data/region2 --bathy-npz data/region2/bathy_slope.npz \
  --teacher-ckpt runs/region2_r05_teacher_dinov2_s42/ema_teacher.pt \
  --output runs/region2_r05_bathymatch_dinov2_s42 \
  --arch dinov2_s --labeled-ratio 0.5 --steps 20000 --seed 42 \
  --alpha 0.70 --priv-temp 1.5 --tau-w 0.50 --kappa 0.50 --lambda-feat 0.5 --lambda-geo 0.5
```

### 4. Three-Fold 2-km Spatial-Block Cross-Validation (`κ = 0.25`)

```bash
for FOLD in 1 2 3; do
  SPLIT="splits/region1_spatial_block_fold${FOLD}_r05.json"
  python -m bathymatch.train_teacher \
    --data data/region1 --bathy-npz data/region1/bathy_slope.npz --split-json "$SPLIT" \
    --output "runs/block_cv/fold${FOLD}_r05_priv_teacher_3ch_s42" \
    --arch resnet50 --input-mode privileged_3ch --labeled-ratio 0.5 --steps 20000 --seed 42

  python -m bathymatch.train_student \
    --data data/region1 --bathy-npz data/region1/bathy_slope.npz --split-json "$SPLIT" \
    --teacher-ckpt "runs/block_cv/fold${FOLD}_r05_priv_teacher_3ch_s42/ema_teacher.pt" \
    --output "runs/block_cv/fold${FOLD}_r05_bathymatch_k025_s42" \
    --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42 --kappa 0.25
done
```

### 5. Cross-Modal Distillation Baselines & Evaluation Utilities

```bash
# Hard-KD, LUPI-KD, or CWD trained with the exact same Stage-0 teacher
python -m bathymatch.train_distill_baselines \
  --method lupi_kd \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --teacher-ckpt runs/region1_r05_teacher_r50_s42/ema_teacher.pt \
  --output runs/region1_r05_lupi_kd_r50_s42 \
  --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42

# 5-fold out-of-fold post-hoc temperature scaling
python scripts/eval_temperature_scaling.py \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --ckpt runs/region1_r05_bathymatch_r50_s42/ema_student.pt \
  --arch resnet50 --labeled-ratio 0.5 --name "BathyMatch (EMA)"

# Slope- and depth-stratified OA & 20-bin ECE diagnosis
python scripts/compute_stratified_diagnosis.py \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --ckpt runs/region1_r05_bathymatch_r50_s42/ema_student.pt \
  --arch resnet50 --input-mode 1ch --name bm_r50

# Aggregate 3-fold spatial-block CV (uncalibrated + val-fitted TS + entropy-ranked AURC)
python scripts/summarize_block_3fold.py \
  --data data/region1 --bathy-npz data/region1/bathy_slope.npz \
  --splits-dir splits --runs-dir runs/block_cv
```

---

## Key Results Summary

All metrics below are evaluated under **backscatter-only deployment** (single-channel input; zero bathymetry at test time) matching the final IEEE TGRS manuscript.

### 1. Region I Three-Run Mean ± SD (ResNet50-DeepLabv3+, Table I)

| Labeled Fraction | Method | mIoU (%) ↑ | OA (%) ↑ | NLL ↓ | Brier ↓ | ECE (%) ↓ | Err95 (%) ↓ | BE3 (%) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1/2 (1,057 tiles)** | KG-LLM | 69.38 ± 1.09 | 85.51 ± 0.58 | 0.793 ± 0.549 | 0.2080 ± 0.0098 | 3.94 ± 0.46 | 1.49 ± 0.31 | 44.60 ± 1.29 |
| | UniMatch | 72.65 ± 0.21 | 87.99 ± 0.14 | 0.562 ± 0.362 | 0.1798 ± 0.0034 | 5.37 ± 0.31 | 2.32 ± 0.29 | 40.86 ± 0.43 |
| | CWD | 72.73 ± 1.99 | 87.92 ± 1.17 | 1.116 ± 0.664 | 0.1875 ± 0.0193 | 6.45 ± 0.85 | 3.37 ± 0.55 | 39.82 ± 0.32 |
| | Hard-KD | 74.07 ± 0.81 | 88.72 ± 0.41 | 0.414 ± 0.149 | 0.1686 ± 0.0076 | 4.88 ± 0.41 | 2.04 ± 0.33 | 39.65 ± 0.22 |
| | LUPI-KD | **74.85 ± 0.18** | **89.10 ± 0.12** | 0.324 ± 0.003 | 0.1639 ± 0.0017 | 4.84 ± 0.12 | 2.22 ± 0.07 | **39.01 ± 0.09** |
| | **BathyMatch (ours)** | 74.79 ± 0.38 | 89.07 ± 0.30 | **0.291 ± 0.005** | **0.1571 ± 0.0033** | **3.17 ± 0.20** | **1.10 ± 0.16** | 39.28 ± 0.20 |
| **1/5 (422 tiles)** | UniMatch | 69.09 ± 0.38 | 86.13 ± 0.30 | **0.482 ± 0.021** | 0.2187 ± 0.0055 | 8.20 ± 0.46 | 4.21 ± 0.36 | 43.10 ± 0.09 |
| | **BathyMatch (ours)** | **72.13 ± 0.87** | **87.51 ± 0.55** | 1.207 ± 0.753\* | **0.1892 ± 0.0116** | **5.28 ± 0.70** | **2.42 ± 0.64** | **39.98 ± 0.12** |
| **1/10 (211 tiles)** | UniMatch | 66.39 ± 1.14 | 84.77 ± 0.61 | 0.653 ± 0.051 | 0.2525 ± 0.0135 | 10.32 ± 0.80 | 6.32 ± 1.07 | 45.16 ± 0.94 |
| | LUPI-KD | 69.96 ± 1.37 | 86.09 ± 0.57 | 0.780 ± 0.200 | 0.2242 ± 0.0094 | 8.59 ± 0.24 | 4.96 ± 0.33 | **40.93 ± 0.08** |
| | Hard-KD | **70.96 ± 2.41** | **86.76 ± 1.21** | **0.485 ± 0.054** | **0.2090 ± 0.0208** | 7.25 ± 1.00 | 3.78 ± 0.58 | 41.11 ± 0.16 |
| | **BathyMatch (ours)** | 70.22 ± 0.80 | 86.22 ± 0.34 | 0.514 ± 0.080 | 0.2105 ± 0.0051 | **6.64 ± 0.18** | **2.84 ± 0.30** | 41.35 ± 0.29 |

*\*At 1/5 labels, raw NLL reflects four anomalously dark outer-swath Sand tiles (0.72%–0.79% of pixels); across the remaining >99.2% of seafloor (pixel NLL ≤ 10), BathyMatch achieves 0.352 ± 0.010 vs. 0.470 ± 0.019 for UniMatch.*

### 2. Cross-Architecture (DINOv2-Small/DPT) & Region II Generalization (Tables II & III)

| Corridor & Setting | Method | mIoU (%) ↑ | OA (%) ↑ | NLL ↓ | ECE (%) ↓ | BE3 (%) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Region I, 1/2 (DINOv2-S/DPT) | UniMatch-V2 | 75.26 | — | 0.466 | 7.17 | 38.24 |
| | **BathyMatch (ours)** | **76.53** | — | **0.334** | **5.54** | **36.98** |
| Region I, 1/5 (DINOv2-S/DPT) | UniMatch-V2 | 70.24 | — | 1.067 | 11.64 | 41.53 |
| | **BathyMatch (ours)** | **74.58** | — | **0.430** | **6.95** | **38.83** |
| Region II, 1/2 (ResNet50) | UniMatch | 70.97 | 88.21 | 0.438 | 7.61 | 48.63 |
| | **BathyMatch (ours)** | **70.98** | **88.55** | **0.352** | **6.42** | **47.82** |
| Region II, 1/2 (DINOv2-S/DPT) | UniMatch-V2 | 75.05 | 90.30 | 0.743 | 8.51 | 45.31 |
| | **BathyMatch (ours)** | **76.12** | **91.10** | **0.498** | **7.42** | **44.81** |

### 3. Along-Shelf Geographic Transfer: 3-Fold 2-km Spatial-Block CV on Region I (1,531 Disjoint Test Tiles, Table V)

| Method (ResNet50, 1/2) | Mean mIoU (%) ↑ | Uncal. NLL ↓ | Uncal. ECE (%) ↓ | Err95 (%) ↓ | BE3 (%) ↓ | AURC (×10³) ↓ | Post-TS NLL ↓ | Post-TS ECE (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UniMatch (backscatter-only) | 60.24 | 0.645 | 10.11 | 5.06 | 46.64 | 56.7 | 0.543 | 6.40 |
| LUPI-KD (distilled) | **61.55** | 0.690 | 10.43 | 5.36 | **45.14** | 58.6 | 0.527 | 4.83 |
| **BathyMatch (`κ = 0.25`)** | 61.06 | **0.539** | **7.50** | **2.97** | 45.40 | **53.9** | **0.495** | **3.46** |

---

## Citation

If you find this code or dataset preparation workflow helpful in your research, please cite:

```bibtex
@article{zhao2026bathymatch,
  author  = {Zhao, Chang and Coauthors},
  title   = {BathyMatch: Bathymetry-Guided Semi-Supervised Seabed Substrate Mapping and Uncertainty Calibration From Multibeam Backscatter},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Code: https://github.com/zhaochang22/BathyMatch}
}
```

## Acknowledgements & License

- Seabed multibeam backscatter, bathymetry, and surficial geology data are provided by the **U.S. Geological Survey California Seafloor Mapping Program (Data Series 781)** ([https://doi.org/10.3133/ds781](https://doi.org/10.3133/ds781)).
- The ASPP and DPT decoder components follow [UniMatch](https://github.com/LiheYoung/UniMatch) and [UniMatch-V2](https://github.com/LiheYoung/UniMatch-V2) (MIT License) with Meta's [DINOv2](https://github.com/facebookresearch/dinov2) encoder (Apache-2.0 License).
- Released under the [MIT License](LICENSE).
