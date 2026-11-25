"""
Test the UR5eRobot LeRobot adapter end-to-end.
Reads observations and prints shapes/values. Does NOT move the robot.
"""
import time
from lerobot.robots.ur5e import UR5eConfig, UR5eRobot

config = UR5eConfig(
    id="ur5e_main",
    ip="192.168.1.100",
    camera_indices={"overhead": 3},
    camera_width=640,
    camera_height=480,
    camera_fps=30,
)

robot = UR5eRobot(config)

print("Observation features:", robot.observation_features)
print("Action features:     ", robot.action_features)

print("\nConnecting...")
robot.connect()

print("\nRunning observation loop for 3 seconds...")
t0 = time.time()
count = 0
while time.time() - t0 < 3.0:
    obs = robot.get_observation()
    count += 1

elapsed = time.time() - t0
print(f"  {count} frames in {elapsed:.1f}s = {count/elapsed:.1f} Hz")

print("\nFinal observation:")
for key, val in obs.items():
    print(f"  {key}: shape={val.shape}, dtype={val.dtype}")

print("\nState (joints rad + gripper 0-1):")
print(" ", obs["observation.state"].tolist())

robot.disconnect()
print("\nAdapter test complete.")
