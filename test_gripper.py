"""Robotiq gripper test: activate, open, close, 50%, open. Usage: python test_gripper.py [robot_ip]"""
import sys
import time
from robotiq_gripper import RobotiqGripper

ROBOT_IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.0.99"  # UR5e
GRIPPER_PORT = 63352

print(f"Connecting to Robotiq gripper via {ROBOT_IP}:{GRIPPER_PORT}...")

gripper = RobotiqGripper()

try:
    gripper.connect(ROBOT_IP, GRIPPER_PORT)
    print("Connected OK")

    print("Activating gripper...")
    gripper.activate(auto_calibrate=False)
    print("Activated OK")

    print("\nOpening gripper...")
    gripper.move_and_wait_for_pos(0, 100, 100)
    print("Open")
    time.sleep(1)

    print("Closing gripper...")
    gripper.move_and_wait_for_pos(255, 100, 100)
    print("Closed")
    time.sleep(1)

    print("Moving to 50%...")
    gripper.move_and_wait_for_pos(128, 100, 100)
    print(f"Position: {gripper.get_current_position()}")
    time.sleep(1)

    print("\nOpening again...")
    gripper.move_and_wait_for_pos(0, 100, 100)

    gripper.disconnect()
    print("Gripper test complete.")

except Exception as e:
    print(f"FAILED: {e}")
    print("\nTroubleshooting:")
    print("  1. Check URCap is installed: Installation -> URCaps")
    print("  2. Check gripper is Activated on the pendant")
    print("  3. Verify port 63352 is not blocked")
