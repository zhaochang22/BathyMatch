#!/usr/bin/env bash
# Reproducible example commands for BathyMatch (IEEE TGRS).
# Override PYTHON, DATA_R1, BATHY_R1, DATA_R2, BATHY_R2, OUT_DIR as needed.
set -euo pipefail

PYTHON="${PYTHON:-python3}"
DATA_R1="${DATA_R1:-data/region1}"
BATHY_R1="${BATHY_R1:-data/region1/bathy_slope.npz}"
DATA_R2="${DATA_R2:-data/region2}"
BATHY_R2="${BATHY_R2:-data/region2/bathy_slope.npz}"
OUT_DIR="${OUT_DIR:-runs/bathymatch}"

# ---------------------------------------------------------------------------
# 1. Region I (1/2 labeled fraction, ResNet50-DeepLabv3+, seed 42)
# ---------------------------------------------------------------------------
echo "=== [1/6] Stage 0: 3-Ch Bathymetry-Assisted Teacher (Region I, 1/2, ResNet50) ==="
"$PYTHON" -m bathymatch.train_teacher \
  --data "$DATA_R1" --bathy-npz "$BATHY_R1" \
  --output "$OUT_DIR/region1_r05_teacher_r50_s42" \
  --arch resnet50 --input-mode privileged_3ch \
  --labeled-ratio 0.5 --steps 20000 --seed 42 --log-every 2000

echo "=== [2/6] Stage 1: 1-Ch BathyMatch Student (Region I, 1/2, ResNet50) ==="
"$PYTHON" -m bathymatch.train_student \
  --data "$DATA_R1" --bathy-npz "$BATHY_R1" \
  --teacher-ckpt "$OUT_DIR/region1_r05_teacher_r50_s42/ema_teacher.pt" \
  --output "$OUT_DIR/region1_r05_bathymatch_r50_s42" \
  --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42 \
  --alpha 0.70 --priv-temp 1.5 --acoust-temp 1.0 --tau-w 0.50 --kappa 0.50 \
  --lambda-feat 0.5 --lambda-geo 0.5 --log-every 2000

# ---------------------------------------------------------------------------
# 2. Region I (1/2 labeled fraction, DINOv2-Small/DPT, seed 42)
# ---------------------------------------------------------------------------
echo "=== [3/6] Stage 0 & Stage 1: DINOv2-Small/DPT (Region I, 1/2) ==="
"$PYTHON" -m bathymatch.train_teacher \
  --data "$DATA_R1" --bathy-npz "$BATHY_R1" \
  --output "$OUT_DIR/region1_r05_teacher_dinov2_s42" \
  --arch dinov2_s --input-mode privileged_3ch \
  --labeled-ratio 0.5 --steps 20000 --seed 42 --log-every 2000

"$PYTHON" -m bathymatch.train_student \
  --data "$DATA_R1" --bathy-npz "$BATHY_R1" \
  --teacher-ckpt "$OUT_DIR/region1_r05_teacher_dinov2_s42/ema_teacher.pt" \
  --output "$OUT_DIR/region1_r05_bathymatch_dinov2_s42" \
  --arch dinov2_s --labeled-ratio 0.5 --steps 20000 --seed 42 \
  --alpha 0.70 --priv-temp 1.5 --acoust-temp 1.0 --tau-w 0.50 --kappa 0.50 \
  --lambda-feat 0.5 --lambda-geo 0.5 --log-every 2000

# ---------------------------------------------------------------------------
# 3. Cross-Modal Distillation Baselines (Hard-KD, LUPI-KD, CWD)
# ---------------------------------------------------------------------------
echo "=== [4/6] Distillation Baselines (Hard-KD, LUPI-KD, CWD) ==="
for METHOD in hard_kd lupi_kd cwd; do
  "$PYTHON" -m bathymatch.train_distill_baselines \
    --method "$METHOD" \
    --data "$DATA_R1" --bathy-npz "$BATHY_R1" \
    --teacher-ckpt "$OUT_DIR/region1_r05_teacher_r50_s42/ema_teacher.pt" \
    --output "$OUT_DIR/region1_r05_${METHOD}_r50_s42" \
    --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42 --log-every 4000
done

# ---------------------------------------------------------------------------
# 4. Region II (Northern California Shelf, Fort Ross & Bodega Head)
# ---------------------------------------------------------------------------
echo "=== [5/6] Region II: Stage 0 Teacher + Stage 1 BathyMatch (ResNet50) ==="
"$PYTHON" -m bathymatch.train_teacher \
  --data "$DATA_R2" --bathy-npz "$BATHY_R2" \
  --output "$OUT_DIR/region2_r05_teacher_r50_s42" \
  --arch resnet50 --input-mode privileged_3ch \
  --labeled-ratio 0.5 --steps 20000 --seed 42 --log-every 2000

"$PYTHON" -m bathymatch.train_student \
  --data "$DATA_R2" --bathy-npz "$BATHY_R2" \
  --teacher-ckpt "$OUT_DIR/region2_r05_teacher_r50_s42/ema_teacher.pt" \
  --output "$OUT_DIR/region2_r05_bathymatch_r50_s42" \
  --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42 \
  --alpha 0.70 --priv-temp 1.5 --tau-w 0.50 --kappa 0.50 \
  --lambda-feat 0.5 --lambda-geo 0.5 --log-every 2000

# ---------------------------------------------------------------------------
# 5. Three-Fold 2-km Spatial-Block Cross-Validation (kappa = 0.25)
# ---------------------------------------------------------------------------
echo "=== [6/6] 3-Fold 2-km Spatial-Block CV on Region I (kappa=0.25) ==="
for FOLD in 1 2 3; do
  SPLIT="splits/region1_spatial_block_fold${FOLD}_r05.json"
  TEACHER_DIR="$OUT_DIR/block_cv/fold${FOLD}_r05_priv_teacher_3ch_s42"
  "$PYTHON" -m bathymatch.train_teacher \
    --data "$DATA_R1" --bathy-npz "$BATHY_R1" --split-json "$SPLIT" \
    --output "$TEACHER_DIR" \
    --arch resnet50 --input-mode privileged_3ch --labeled-ratio 0.5 --steps 20000 --seed 42 --log-every 5000

  "$PYTHON" -m bathymatch.train_student \
    --data "$DATA_R1" --bathy-npz "$BATHY_R1" --split-json "$SPLIT" \
    --teacher-ckpt "$TEACHER_DIR/ema_teacher.pt" \
    --output "$OUT_DIR/block_cv/fold${FOLD}_r05_bathymatch_k025_s42" \
    --arch resnet50 --labeled-ratio 0.5 --steps 20000 --seed 42 \
    --kappa 0.25 --log-every 5000
done

echo "=== Example runs complete. Summarize with: ==="
echo "  $PYTHON scripts/summarize_all.py --runs-dir $OUT_DIR"
