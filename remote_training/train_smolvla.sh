#!/usr/bin/env bash
# Fine-tune SmolVLA on the UR5e pitcher-grasp demonstrations on a machine with an NVIDIA GPU.
# Usage:  ./train_smolvla.sh [grasp|pour]     (env: BATCH=32 STEPS=20000 WORKERS=4)
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-grasp}"
BATCH="${BATCH:-32}"; STEPS="${STEPS:-20000}"; WORKERS="${WORKERS:-4}"
DATA="$PWD/ur5e_pitcher_snapshot_21ep"

if [ "$MODE" = "grasp" ]; then EPISODES="[0,1,2,3,4,5,6,7,8,9,10]"          # "grasp the clear pitcher"
elif [ "$MODE" = "pour" ]; then EPISODES="[11,12,13,14,15,16,17,18,19,20]"  # "pour water from the clear pitcher into the cup"
else echo "mode must be grasp or pour"; exit 1; fi

python - <<'PY'
import torch, sys
assert torch.cuda.is_available(), "No CUDA GPU visible to PyTorch - install a CUDA build of torch first"
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory/2**30:.0f} GB, torch {torch.__version__}, CUDA {torch.version.cuda}")
PY

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="local/ur5e_${MODE}" \
  --dataset.root="$DATA" \
  --dataset.episodes="$EPISODES" \
  --rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 \
  --policy.device=cuda --policy.push_to_hub=false \
  --batch_size="$BATCH" --steps="$STEPS" --num_workers="$WORKERS" \
  --log_freq=50 --save_freq=2000 \
  --output_dir="outputs/ur5e_${MODE}_smolvla"
