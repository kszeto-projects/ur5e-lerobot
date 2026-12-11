#!/usr/bin/env bash
# Run the SmolVLA UR5e policy on the Jetson GPU inside the dustynv/pytorch container.
# Reuses the project .venv's pure packages (lerobot deps, ur_rtde, cv2...) but the container's CUDA torch.
#   deploy/run_gpu.sh robot --dry-run            # live inference, arm never moves
#   deploy/run_gpu.sh robot --duration 10        # live run (asks for confirmation)
#   MODEL=all deploy/run_gpu.sh robot --task "pour water from the clear pitcher into the cup"   # grasp+pour model
#   THEN=all deploy/run_gpu.sh robot --duration 120    # grasp model, then hand off to the grasp+pour model's pour task
#   deploy/run_gpu.sh python -c "import torch;print(torch.cuda.is_available())"
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMG=ur5e-smolvla:gpu
SP="$ROOT/.venv/lib/python3.12/site-packages"
SHIM="$ROOT/deploy/.gpu_site"
if [ ! -d "$SHIM" ]; then   # symlink every venv package except torch/CUDA/numpy (container provides those)
  mkdir -p "$SHIM"; cp "$ROOT/deploy/sitecustomize_gpu.py" "$SHIM/sitecustomize.py"
  for f in "$SP"/*; do
    case "$(basename "$f")" in torch|torch-*|torchgen|torchvision|torchvision-*|torchvision.libs|triton*|nvidia*|numpy|numpy-*|numpy.libs|__pycache__|*.pth) continue;; esac
    ln -s "$f" "$SHIM/$(basename "$f")"
  done
fi
MODE="$1"; shift
# Camera window on the robot PC screen: let the container's root user draw on the local X display.
X11=()
if [ -n "${DISPLAY:-}" ] && [ -d /tmp/.X11-unix ]; then
  xhost +SI:localuser:root >/dev/null 2>&1 || true
  X11=(-e DISPLAY="$DISPLAY" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix)
fi
DOCKER=(docker run --rm -i $([ -t 0 ] && echo -t || true) --runtime nvidia --network host --privileged -v /dev:/dev -v "$ROOT:$ROOT" -w "$ROOT" "${X11[@]}"
  -e PYTHONPATH="$SHIM:$ROOT/lerobot/src:$ROOT" -e HF_HUB_OFFLINE=1 -e HF_HUB_CACHE="$ROOT/deploy/ur5e_grasp_smolvla/hf_cache/hub" "$IMG")
if [ "$MODE" = python ]; then exec "${DOCKER[@]}" python3 "$@"; fi
# MODEL=grasp (default) | all (grasp + pour). The runner script and HF cache are shared; only the checkpoint differs.
MODEL="${MODEL:-grasp}"
CK="$ROOT/deploy/ur5e_${MODEL}_smolvla"
RUNNER="$ROOT/deploy/ur5e_grasp_smolvla"
TASK_ARGS=(); [ "$MODEL" = grasp ] && TASK_ARGS=(--task "grasp the clear pitcher")
# THEN=all: after the grasp is confirmed, hand off to that model's checkpoint (pour task by default)
[ -n "${THEN:-}" ] && TASK_ARGS+=(--then-checkpoint "$ROOT/deploy/ur5e_${THEN}_smolvla/model")
CAMS=$("$ROOT/.venv/bin/python" -c "from camera_paths import camera_paths as c;p=c();print(p['overhead'],p['wrist'])")
set -- --overhead "opencv:${CAMS% *}" --wrist "opencv:${CAMS#* }" --gripper-open-pct 40 "${TASK_ARGS[@]}" "$@"
exec "${DOCKER[@]}" python3 "$RUNNER/run_smolvla_ur5e.py" "$MODE" --checkpoint "$CK/model" "$@"
