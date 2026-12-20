#!/usr/bin/env bash
# Fine-tune smolvla_base on the recorded UR3 dataset (see README).
set -euo pipefail

DATASET="${DATASET:-local/ur3_pick_place}"
DATASET_ROOT="${DATASET_ROOT:-$HOME/.cache/huggingface/lerobot/$DATASET}"
OUT="${OUT:-outputs/train/smolvla_ur3_$(date +%Y%m%d_%H%M)}"
STEPS="${STEPS:-20000}"
BATCH="${BATCH:-64}"          # 64 needs ~24 GB VRAM; use 16-32 on smaller GPUs

if [ -e "$OUT" ]; then echo "$OUT exists, refusing to overwrite"; exit 1; fi

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id="$DATASET" \
  --dataset.root="$DATASET_ROOT" \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2", "observation.images.side": "observation.images.camera3"}' \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --save_freq=5000 \
  --log_freq=100 \
  --output_dir="$OUT" \
  --job_name=smolvla_ur3 \
  --trackio.enable=false \
  2>&1 | tee "${OUT}.log"
