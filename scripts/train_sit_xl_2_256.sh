#!/bin/bash
set -e

# Activate the conda environment
CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"

conda activate ai


DATA_DIR="/opt/data/batik-cd-ae"
OUTPUT_DIR="/opt/output/batik-fm/sit-xl-2-256-repa/"
WANDB_DIR="/opt/output/wandb/sit-xl-2-256-repa/"
WANDB_PROJ="batik-fm"
EXP_NAME="sit-xl-2-256-repa"

ORIGINAL_BATCH_SIZE=256
ORIGINAL_MAX_TRAIN_STEPS=4000000

DIVIDE_FACTOR=32

BATCH_SIZE=$((ORIGINAL_BATCH_SIZE / DIVIDE_FACTOR))
MAX_TRAIN_STEPS=$((ORIGINAL_MAX_TRAIN_STEPS * DIVIDE_FACTOR))

accelerate launch \
  --num_machines 1 \
  train_fm.py \
  --torch-compile \
  --mixed-precision "bf16" \
  --project-name "${WANDB_PROJ}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --wandb-dir "${WANDB_DIR}" \
  --exp-name "${EXP_NAME}" \
  --model "SiT-XL/2" \
  --num-classes 20 \
  --attn-func "base" \
  --resolution 256 \
  --seed 0 \
  --P-mean 0.0 \
  --batch-size ${BATCH_SIZE} \
  --max-train-steps ${MAX_TRAIN_STEPS} \
  --proj-coeff 0.5  # proj-coeff > 0 to enable REPA, otherwise set proj-coeff = 0 for standard training
