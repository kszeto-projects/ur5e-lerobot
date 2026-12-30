"""
Test the UR5eFollower LeRobot robot end-to-end.
Reads observations and prints shapes/values. Does NOT move the robot.

Usage: python test_robot_adapter.py [--ip 192.168.0.99] [--cameras] [--no-gripper]
"""
import argparse
import time
from pathlib import Path

from camera_paths import camera_paths
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.ur5e_follower import UR5eFollower, UR5eFollowerConfig

parser = argparse.ArgumentParser()
parser.add_argument("--ip", default="192.168.0.99")
parser.add_argument("--cameras", action="store_true", help="also read the side (RealSense), front (RealSense, if plugged in) and wrist (Orbbec) cameras")
parser.add_argument("--no-gripper", action="store_true")
args = parser.parse_args()

cameras = {}
if args.cameras:
    cameras = {
        name: OpenCVCameraConfig(
            index_or_path=Path(path), width=640, height=480, fps=30, fourcc="MJPG" if name == "wrist" else None
        )
        for name, path in camera_paths().items()
    }

robot = UR5eFollower(
    UR5eFollowerConfig(id="ur5e_follower", ip=args.ip, use_gripper=not args.no_gripper, cameras=cameras)
)

print("Observation features:", robot.observation_features)
print("Action features:     ", robot.action_features)

print("\nConnecting...")
robot.connect()

try:
    print("\nRunning observation loop for 3 seconds...")
    t0 = time.time()
    count = 0
    while time.time() - t0 < 3.0:
        obs = robot.get_observation()
        count += 1

    elapsed = time.time() - t0
    print(f"  {count} frames in {elapsed:.1f}s = {count / elapsed:.1f} Hz")

    print("\nFinal observation:")
    for key, val in obs.items():
        shape = getattr(val, "shape", None)
        print(f"  {key}: {shape if shape is not None else round(val, 4)}")
finally:
    robot.disconnect()

print("\nRobot test complete.")
