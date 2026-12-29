#!/usr/bin/env bash
# Set up ./lerobot (upstream huggingface/lerobot) with the UR5e / UR3e integration from this folder.
#   lerobot_patches/apply.sh [LEROBOT_DIR]        (default: ../lerobot)
# - clones upstream at the pinned commit if LEROBOT_DIR does not exist
# - copies src/ (UR5eFollower, UR3eLeader) over it and applies the two small patches that register them
# Safe to run again. THIS FOLDER IS THE SOURCE OF TRUTH: edit the files here, then re-run this script
# (it overwrites the copies inside lerobot/).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LEROBOT="${1:-$(dirname "$HERE")/lerobot}"
PIN=83a9ac3d88f7426c9b460449d4e04bc3233c3a15   # upstream commit this was developed against (LeRobot 0.7.1)
if [ ! -d "$LEROBOT/src/lerobot" ]; then
  echo "cloning huggingface/lerobot into $LEROBOT"
  git clone https://github.com/huggingface/lerobot.git "$LEROBOT"
  git -C "$LEROBOT" checkout "$PIN"
fi
rsync -a --exclude='__pycache__' "$HERE/src/" "$LEROBOT/src/"
for p in "$HERE"/patches/*.patch; do
  if patch -p1 -R --dry-run -s -d "$LEROBOT" < "$p" >/dev/null 2>&1; then
    echo "already applied: $(basename "$p")"
  else
    patch -p1 -s -d "$LEROBOT" < "$p" && echo "applied: $(basename "$p")"
  fi
done
echo "done: $LEROBOT now has ur5e_follower and ur3e_leader (upstream pin $PIN)"
