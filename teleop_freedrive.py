"""
Freedrive teleoperation for UR5e + LeRobot data collection.

Controls:
  SPACE       - toggle freedrive ON/OFF (physically guide the arm)
  R           - start recording episode
  S           - stop & save episode
  D           - discard current episode
  Q           - quit

Workflow per episode:
  1. Press R to start recording
  2. Press SPACE to enable freedrive, guide the arm
  3. Press SPACE again to disable freedrive (arm holds position)
  4. Press S to save, D to discard, then repeat
"""

import sys
import time
import threading
from pathlib import Path
from dataclasses import dataclass, field

import torch
import numpy as np
import cv2

# Add project root so robotiq_gripper is importable
sys.path.insert(0, str(Path(__file__).parent))

from lerobot.robots.ur5e import UR5eConfig, UR5eRobot

# ── keyboard input (non-blocking) ────────────────────────────────────────────
import msvcrt  # Windows only

def get_key() -> str | None:
    """Return pressed key or None. Non-blocking."""
    if msvcrt.kbhit():
        ch = msvcrt.getch()
        try:
            return ch.decode("utf-8").lower()
        except UnicodeDecodeError:
            return None
    return None


# ── Episode storage ───────────────────────────────────────────────────────────
@dataclass
class Episode:
    frames: list = field(default_factory=list)   # list of dicts {obs, action}
    start_time: float = field(default_factory=time.time)

    def add_frame(self, obs: dict, action: torch.Tensor):
        self.frames.append({"obs": obs, "action": action})

    def duration(self) -> float:
        return time.time() - self.start_time

    def __len__(self):
        return len(self.frames)


# ── Main teleoperation loop ───────────────────────────────────────────────────
def main():
    config = UR5eConfig(
        id="ur5e_main",
        ip="192.168.1.100",
        camera_indices={"overhead": 3},
        camera_width=640,
        camera_height=480,
        camera_fps=30,
        joint_speed=0.5,
        joint_acceleration=0.5,
    )

    robot = UR5eRobot(config)

    print("Connecting to robot...")
    robot.connect()
    print("Connected.\n")

    print(__doc__)
    print("─" * 50)

    HZ = 30
    dt = 1.0 / HZ

    freedrive_on = False
    recording = False
    episode: Episode | None = None
    saved_episodes = []
    episode_count = 0

    save_dir = Path("episodes")
    save_dir.mkdir(exist_ok=True)

    try:
        while True:
            t_start = time.time()

            # ── get observation ───────────────────────────────────────────
            obs = robot.get_observation()
            current_joints = obs["observation.state"]  # 7-dim tensor

            # ── handle keypress ───────────────────────────────────────────
            key = get_key()

            if key == " ":
                freedrive_on = not freedrive_on
                if freedrive_on:
                    robot._rtde_c.freedriveMode()
                    print("[FREEDRIVE ON]  Guide the arm freely")
                else:
                    robot._rtde_c.endFreedriveMode()
                    print("[FREEDRIVE OFF] Arm holding position")

            elif key == "r":
                if not recording:
                    recording = True
                    episode = Episode()
                    print(f"\n[REC] Episode {episode_count + 1} started")
                else:
                    print("[REC] Already recording")

            elif key == "s":
                if recording and episode and len(episode) > 0:
                    recording = False
                    if freedrive_on:
                        robot._rtde_c.endFreedriveMode()
                        freedrive_on = False
                    path = save_dir / f"episode_{episode_count:04d}.pt"
                    torch.save(episode.frames, path)
                    print(f"[SAVED] Episode {episode_count} — {len(episode)} frames "
                          f"({episode.duration():.1f}s) → {path}")
                    saved_episodes.append(path)
                    episode_count += 1
                    episode = None
                else:
                    print("[SAVE] Nothing to save")

            elif key == "d":
                if recording:
                    recording = False
                    if freedrive_on:
                        robot._rtde_c.endFreedriveMode()
                        freedrive_on = False
                    n = len(episode) if episode else 0
                    episode = None
                    print(f"[DISCARDED] Episode ({n} frames)")
                else:
                    print("[DISCARD] Not recording")

            elif key == "q":
                print("\nQuitting...")
                break

            # ── record frame ─────────────────────────────────────────────
            if recording and episode is not None:
                episode.add_frame(obs, current_joints.clone())

            # ── status line ───────────────────────────────────────────────
            rec_str  = f"REC {len(episode):4d}fr" if recording and episode else "       "
            free_str = "FREEDRIVE" if freedrive_on else "         "
            joints   = [f"{j:.2f}" for j in current_joints[:6].tolist()]
            gripper  = f"{current_joints[6].item():.2f}"
            print(
                f"\r{rec_str} | {free_str} | joints={joints} grip={gripper}   ",
                end="", flush=True
            )

            # ── maintain rate ─────────────────────────────────────────────
            elapsed = time.time() - t_start
            sleep_t = dt - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        if freedrive_on:
            robot._rtde_c.endFreedriveMode()
        robot.disconnect()
        print(f"\nSession complete. {episode_count} episodes saved to '{save_dir}/'")


if __name__ == "__main__":
    main()
