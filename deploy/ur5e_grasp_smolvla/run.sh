#!/usr/bin/env bash
# Run the UR5e grasp SmolVLA policy. Activate the robot PC's LeRobot environment first.
#   ./run.sh robot --overhead realsense:<serial> --wrist opencv:<index> --dry-run
#   ./run.sh robot --overhead realsense:<serial> --wrist opencv:<index> --duration 10
#   ./run.sh offline --dataset /path/to/ur5e_pitcher_snapshot_21ep --episodes 0
# Any other run_smolvla_ur5e.py flag can be appended (see ./run.sh robot --help).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:?usage: ./run.sh robot|offline [flags...]}"; shift

# Everything the model needs is in this folder: no internet / Hugging Face download required.
export HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HERE/hf_cache/hub"

EXTRA=()
if [ "$MODE" = "robot" ] && [[ " $* " != *" --task "* ]]; then
  EXTRA+=(--task "grasp the clear pitcher")  # exact training instruction
fi

exec python "$HERE/run_smolvla_ur5e.py" "$MODE" --checkpoint "$HERE/model" "${EXTRA[@]}" "$@"
