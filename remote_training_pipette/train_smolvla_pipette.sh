#!/usr/bin/env bash
# Fine-tune SmolVLA on the UR5e pipette pick-and-place demonstrations (NVIDIA GPU required).
# Usage:  ./train_smolvla_pipette.sh [base|checkpoint|both]      (default: base)
#   base        start from lerobot/smolvla_base
#   checkpoint  start from ./checkpoint (the earlier UR5e model, only in bundles made with a CHECKPOINT_DIR)
#   both        run base, then checkpoint, with identical settings so they can be compared on the robot
# env: STEPS=10000 BATCH=32 WORKERS=4 LR=<policy.optimizer_lr, default from the policy> SAVE_FREQ=2000
set -euo pipefail
cd "$(dirname "$0")"
START="${1:-base}"
BATCH="${BATCH:-32}"; STEPS="${STEPS:-10000}"; WORKERS="${WORKERS:-4}"; SAVE_FREQ="${SAVE_FREQ:-2000}"
DATA="$PWD/dataset"
[ -f "$DATA/meta/info.json" ] || { echo "dataset/ missing: build the bundle with make_bundle.sh"; exit 1; }

python - <<'PY'
import torch
assert torch.cuda.is_available(), "No CUDA GPU visible to PyTorch - install a CUDA build of torch first"
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory/2**30:.0f} GB, torch {torch.__version__}, CUDA {torch.version.cuda}")
PY

train() {  # $1 = policy path, $2 = output name
  local extra=(); [ -z "${LR:-}" ] || extra+=(--policy.optimizer_lr="$LR")
  lerobot-train \
    --policy.path="$1" \
    --dataset.repo_id="local/ur5e_pipette" --dataset.root="$DATA" \
    --rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
    --policy.empty_cameras=1 \
    --policy.device=cuda --policy.push_to_hub=false \
    --batch_size="$BATCH" --steps="$STEPS" --num_workers="$WORKERS" \
    --log_freq=50 --save_freq="$SAVE_FREQ" \
    --output_dir="outputs/$2" "${extra[@]}"
  check_stats "outputs/$2"
}

# The joint ranges of the new setup differ from the old one: confirm the trained model normalises with the NEW dataset's
# statistics (not the old checkpoint's). Prints a warning if not.
check_stats() {
  python - "$1" "$DATA" <<'PY' || true
import glob, json, sys
import numpy as np
from safetensors.numpy import load_file
out, data = sys.argv[1], sys.argv[2]
files = glob.glob(f"{out}/checkpoints/last/pretrained_model/policy_preprocessor_step_*_normalizer_processor.safetensors")
if not files: print("check_stats: no normalizer file found in", out); sys.exit()
st = load_file(files[0]); ds = json.load(open(f"{data}/meta/stats.json"))["action"]
ok = np.allclose(st["action.min"], ds["min"], atol=1e-3) and np.allclose(st["action.max"], ds["max"], atol=1e-3)
print(("OK: " if ok else "WARNING: ") + "action normalisation " + ("matches the new dataset" if ok else
      "does NOT match the new dataset stats - the robot runner would clip/scale with the wrong ranges"))
PY
}

case "$START" in
  base)       train lerobot/smolvla_base ur5e_pipette_from_base ;;
  checkpoint) [ -d checkpoint ] || { echo "no ./checkpoint in this bundle (rebuild with a CHECKPOINT_DIR)"; exit 1; }
              train "$PWD/checkpoint" ur5e_pipette_from_checkpoint ;;
  both)       [ -d checkpoint ] || { echo "no ./checkpoint in this bundle (rebuild with a CHECKPOINT_DIR)"; exit 1; }
              train lerobot/smolvla_base ur5e_pipette_from_base
              train "$PWD/checkpoint" ur5e_pipette_from_checkpoint ;;
  *) echo "usage: $0 [base|checkpoint|both]"; exit 1 ;;
esac
echo "Done. Copy outputs/<run>/checkpoints/last/pretrained_model back to the robot PC (deploy/ur5e_pipette_smolvla/model)."
