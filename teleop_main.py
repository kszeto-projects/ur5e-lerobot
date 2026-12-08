"""
Main teleoperation script: UR3e leader (hand-guided freedrive) -> UR5e follower, with cameras.

Built on the LeRobot classes (UR3eLeader / UR5eFollower). Start new work (recording, policies, ...) in
`on_step()` below.

Controls:
  SPACE   - toggle UR3e freedrive. When turning it ON you are asked whether the UR5e should follow:
              y = UR5e slowly moves to match the UR3e pose (if needed), then freedrive + follow start
              n = freedrive only, UR5e does not move
              any other key = cancel
  E       - toggle FOLLOW on/off while the UR3e is in freedrive (same prompt / slow match move)
  V       - toggle the live camera window
  Q       - quit (freedrive and following are always stopped on exit)

SAFETY: the UR5e moves while FOLLOW is on. Keep both e-stops in reach and the workspace clear.
UR5e joint steps are clipped to --max-step rad per cycle.

Usage:
  python teleop_main.py [--no-cameras] [--no-display] [--gripper] [--hz 30] [--max-step 0.05]

Requires Remote Control enabled on both pendants and no program running.
Close any other camera viewer (test_camera_stream.py) first: only one process can open a camera.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # robotiq_gripper, teleop_freedrive.Keyboard

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.ur5e_follower import JOINT_NAMES, UR5eFollower, UR5eFollowerConfig
from lerobot.teleoperators.ur3e_leader import UR3eLeader, UR3eLeaderConfig
from teleop_freedrive import Keyboard

ALIGN_TOLERANCE = 0.05  # rad; below this the arms count as already aligned

# Stable /dev/v4l/by-id paths (device numbers change between boots). Find them with test_cameras.py.
CAMERA_PATHS = {
    "overhead": "/dev/v4l/by-id/usb-Intel_R__RealSense_TM__Depth_Camera_435_Intel_R__RealSense_TM__Depth_Camera_435-video-index0",
    "wrist": "/dev/v4l/by-id/usb-Orbbec_R__Orbbec_Gemini_335Lg_CP4R84P000G2-video-index0",
}

# Both cameras share one USB 2.0 bus; two uncompressed 640x480@30 streams saturate it and the wrist camera
# stalls after a few seconds. MJPG (compressed) on the wrist camera fixes that.
CAMERA_FOURCC = {"wrist": "MJPG"}


def on_step(obs: dict, action: dict, following: bool) -> None:
    """Called once per control cycle with the follower's observation and the action (UR5e joint targets,
    gripper 0-1) taken from the leader. `obs` holds '<joint>.pos' floats plus 'overhead' / 'wrist'
    (H, W, 3) uint8 RGB images. `action` is the clipped command actually sent while following.

    TODO: start work here, e.g. record (obs, action) frames to a LeRobotDataset, or run a policy.
    """


WINDOW = "cameras (V to hide)"
_window_ready = False


def show_cameras(obs: dict, camera_names: list[str]) -> None:
    global _window_ready
    if not _window_ready:
        # Fixed 1280x480 window. The desktop may open it behind the editor / terminal: find it with
        # Alt+Tab / the Activities overview ("cameras (V to hide)").
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 1280, 480)
        _window_ready = True
    frames = []
    for name in camera_names:
        img = cv2.cvtColor(obs[name], cv2.COLOR_RGB2BGR)  # LeRobot cameras return RGB; OpenCV shows BGR
        cv2.putText(img, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        frames.append(img)
    if frames:
        cv2.imshow(WINDOW, np.hstack(frames))
    cv2.waitKey(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="UR3e leader -> UR5e follower teleoperation")
    parser.add_argument("--leader-ip", default="192.168.0.111", help="UR3e (leader) IP")
    parser.add_argument("--follower-ip", default="192.168.0.99", help="UR5e (follower) IP")
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--max-step", type=float, default=0.05, help="max UR5e joint step per cycle (rad)")
    parser.add_argument("--no-cameras", action="store_true", help="don't open the cameras")
    parser.add_argument("--no-display", action="store_true", help="open the cameras but start with no window")
    parser.add_argument("--gripper", action="store_true", help="enable the Robotiq gripper on the UR5e")
    args = parser.parse_args()

    cameras = {}
    if not args.no_cameras:
        cameras = {
            name: OpenCVCameraConfig(
                index_or_path=Path(path), width=640, height=480, fps=30, fourcc=CAMERA_FOURCC.get(name)
            )
            for name, path in CAMERA_PATHS.items()
        }

    leader = UR3eLeader(UR3eLeaderConfig(id="ur3e_leader", ip=args.leader_ip))
    follower = UR5eFollower(
        UR5eFollowerConfig(
            id="ur5e_follower",
            ip=args.follower_ip,
            use_gripper=args.gripper,
            control_hz=args.hz,
            max_relative_target=args.max_step,
            cameras=cameras,
        )
    )

    print("Connecting to leader (UR3e) and follower (UR5e)...")
    leader.connect()
    try:
        follower.connect()
    except Exception:
        leader.disconnect()
        raise
    print("Connected.\n")
    print(__doc__)
    print("─" * 50)

    dt = 1.0 / args.hz
    camera_names = list(cameras)
    display = bool(camera_names) and not args.no_display
    following = False
    pending = None  # None | 'freedrive' | 'follow': waiting for a y/n answer

    def match_and_follow() -> bool:
        """Slowly move the UR5e onto the UR3e pose if needed, then start following. True on success."""
        nonlocal following
        follower_q = follower.get_joint_positions()
        leader.align_to(follower_q)
        target = [leader.get_action()[f"{n}.pos"] for n in JOINT_NAMES]
        diff = max(abs(t - q) for t, q in zip(target, follower_q))
        if diff > ALIGN_TOLERANCE:
            print(f"\n[FOLLOW] UR5e is {diff:.2f} rad from the UR3e pose; moving it slowly to match...")
            if not follower.move_to(target, speed=0.2, acceleration=0.3):
                print("[FOLLOW] UR5e move failed (protective stop, limits or unreachable pose). Not following.")
                return False
        following = True
        print("[FOLLOW ON]  UR5e is following the UR3e")
        return True

    def set_freedrive(on: bool) -> None:
        leader.set_freedrive(on)
        print("[FREEDRIVE ON]  Guide the UR3e freely" if on else "[FREEDRIVE OFF] UR3e holding position")

    def stop_following() -> None:
        nonlocal following
        if following:
            follower.stop()
            following = False
            print("\n[FOLLOW OFF] UR5e stopped")

    try:
        with Keyboard() as kb:
            while True:
                t_start = time.time()
                key = kb.get_key()

                # ── answer to "should the UR5e follow?" ────────────────────
                if pending and key is not None:
                    answered, pending = pending, None
                    if key == "y":
                        # The UR3e is still holding position here, so the UR5e can safely match it first.
                        if match_and_follow() and answered == "freedrive":
                            set_freedrive(True)
                        elif answered == "freedrive":
                            print("[FREEDRIVE] Not enabled (UR5e could not match). Press SPACE to retry.")
                    elif key == "n" and answered == "freedrive":
                        set_freedrive(True)
                    else:
                        print("\n[CANCELLED]")
                    key = None

                if key == " ":
                    if leader.freedrive_on:
                        stop_following()
                        set_freedrive(False)
                    else:
                        pending = "freedrive"
                        print("\nEnable freedrive on the UR3e. Should the UR5e follow? "
                              "(y = follow, moving slowly to match the pose if needed / n = freedrive only / "
                              "other = cancel). Clear the workspace.")
                elif key == "e":
                    if following:
                        stop_following()
                    elif leader.freedrive_on:
                        pending = "follow"
                        print("\nShould the UR5e follow? It will move slowly to match the UR3e pose if needed. "
                              "(y = yes / other = cancel)")
                    else:
                        print("\n[FOLLOW] Enable UR3e freedrive first (SPACE)")
                elif key == "v":
                    if camera_names:
                        display = not display
                        if not display:
                            cv2.destroyAllWindows()
                            globals()["_window_ready"] = False
                elif key == "q":
                    print("\nQuitting...")
                    break

                # ── observe, act ────────────────────────────────────────────
                action = leader.get_action()
                if following:
                    action = follower.send_action(action)  # arm command first: never wait on cameras
                obs = follower.get_observation()

                on_step(obs, action, following)

                if display:
                    show_cameras(obs, camera_names)

                joints = [f"{obs[f'{n}.pos']:.2f}" for n in JOINT_NAMES]
                state = f"{'FREEDRIVE' if leader.freedrive_on else '         '} | {'FOLLOW' if following else '      '}"
                print(f"\r{state} | UR5e q={joints}   ", end="", flush=True)

                sleep_t = dt - (time.time() - t_start)
                if sleep_t > 0:
                    time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception:
        import traceback

        print("\n\n*** teleop stopped by an error (the UR5e is being stopped): ***")
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()
        for step in (stop_following, lambda: leader.set_freedrive(False), follower.disconnect, leader.disconnect):
            try:
                step()
            except Exception as e:  # keep cleaning up the rest
                print(f"cleanup error: {e}")
        print("Disconnected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
