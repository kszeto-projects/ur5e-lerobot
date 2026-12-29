#!/usr/bin/env bash
# Build the remote-training tarball for a recorded dataset (run on the robot PC).
#   ./make_bundle.sh DATASET_DIR [CHECKPOINT_DIR]
#     DATASET_DIR     a finalized LeRobot dataset, e.g. ../datasets/ur5e_pipette_holder
#     CHECKPOINT_DIR  optional pretrained_model folder to allow START=checkpoint,
#                     e.g. ../deploy/ur5e_all_smolvla/model   (adds ~0.9 GB)
# Output: remote_training_pipette_bundle.tar.gz next to this script.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"
DATA="${1:?usage: $0 DATASET_DIR [CHECKPOINT_DIR]}"; CKPT="${2:-}"
[ -f "$DATA/meta/info.json" ] || { echo "$DATA is not a LeRobot dataset (no meta/info.json)"; exit 1; }
[ -z "$CKPT" ] || [ -f "$CKPT/model.safetensors" ] || { echo "$CKPT has no model.safetensors (give the pretrained_model folder)"; exit 1; }
OUT="$HERE/remote_training_pipette_bundle.tar.gz"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
B="$STAGE/remote_training"; mkdir -p "$B"
ln -s "$(realpath "$DATA")" "$B/dataset"
ln -s "$ROOT/lerobot" "$B/lerobot"
[ -z "$CKPT" ] || ln -s "$(realpath "$CKPT")" "$B/checkpoint"
cp "$HERE/train_smolvla_pipette.sh" "$HERE/README.md" "$B/"
tar czhf "$OUT" \
  --exclude='remote_training/lerobot/.git' --exclude='remote_training/lerobot/docs' \
  --exclude='remote_training/lerobot/tests' --exclude='remote_training/lerobot/examples' \
  --exclude='remote_training/lerobot/media' --exclude='remote_training/lerobot/benchmarks' \
  --exclude='remote_training/lerobot/docker' --exclude='remote_training/lerobot/outputs' \
  --exclude='remote_training/lerobot/.cache' --exclude='__pycache__' \
  --exclude='remote_training/dataset/images' \
  -C "$STAGE" remote_training
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
python3 - "$DATA" <<'PY' 2>/dev/null || true
import json,sys; i=json.load(open(sys.argv[1]+"/meta/info.json"))
print(f"dataset: {i.get('total_episodes')} episodes, {i.get('total_frames')} frames @ {i.get('fps')} fps")
PY
