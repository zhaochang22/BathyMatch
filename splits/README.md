# Dataset Partitions & Spatial-Block Split Manifests

This directory contains the exact lightweight text/JSON manifests defining all train/validation/test tile partitions used in the paper (no raw imagery or `.npz`/`.tif` binary files are included).

## 1. Standard Tile-Level Partitions

All $2$-m USGS CSMP Data Series 781 mosaics are tiled into non-overlapping $128 \times 128$ ($256 \times 256$~m) complete tiles (split seed `42`):

| File | Study Corridor | Total Tiles | Train (80%) | Test (20%) | Labeled Ratios |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `region1_tiles.csv` / `region1_metadata.json` | **Region I**: Central California Shelf (Morro Bay & Point Buchon) | 2,643 | 2,114 | 529 | 1/2 (1,057), 1/5 (422), 1/10 (211) |
| `region2_tiles.csv` / `region2_metadata.json` | **Region II**: Northern California Shelf (Fort Ross & Bodega Head) | 3,061 | 2,449 | 612 | 1/2 (1,224) |

In `*_tiles.csv`, each row records `(index, row, col, west_m, north_m, split, label_rank)`. For a given `--labeled-ratio` $r \in \{0.5, 0.2, 0.1\}$, `bathymatch.data.split_indices` selects the first $\lfloor r \cdot N_{\text{train}} \rfloor$ training tiles ordered by ascending `label_rank` as `labeled_train`, assigns the remaining training tiles to `unlabeled_train`, and holds out all `split == "test"` tiles for evaluation.

## 2. Three-Fold 2-km Spatial-Block Cross-Validation (Region I)

To eliminate tile-adjacency leakage along the $34$-km north–south Region I corridor, the corridor is divided into $17$ contiguous $2$-km north–south strips indexed $0$–$16$. Each fold holds out three disjoint $2$-km test strips paired with three non-adjacent validation strips (used for hyperparameter selection and post-hoc temperature scaling), while the remaining $11$ strips are partitioned into `labeled_train` and `unlabeled_train`:

| Manifest | Fold | Held-Out Test Strips | Validation Strips | Labeled Train | Unlabeled Train | Val | Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `region1_spatial_block_fold1_r05.json` | Fold 1 (1/2) | `{2, 8, 15}` | `{0, 6, 13}` | 866 | 867 | 396 | 514 |
| `region1_spatial_block_fold1_r01.json` | Fold 1 (1/10) | `{2, 8, 15}` | `{0, 6, 13}` | 173 | 1,560 | 396 | 514 |
| `region1_spatial_block_fold2_r05.json` | Fold 2 (1/2) | `{1, 7, 13}` | `{3, 9, 15}` | 823 | 823 | 579 | 418 |
| `region1_spatial_block_fold3_r05.json` | Fold 3 (1/2) | `{3, 9, 14}` | `{1, 5, 16}` | 827 | 828 | 389 | 599 |

Across Folds 1–3, the held-out test sets cover **1,531 unique, geographically disjoint tiles** ($58\%$ of Region I), with all five substrate classes represented in every subset. Pass any manifest directly via `--split-json splits/region1_spatial_block_fold1_r05.json`.
