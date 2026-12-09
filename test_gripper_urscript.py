"""
Test the Robotiq gripper through URScript sent to port 30002 (no foot pedal, no teleop).

Sequence: status -> activate -> open -> close -> open, reading the gripper position back after each move.
The robot reports through RTDE registers, so nothing needs to listen on the network.

Usage:  python test_gripper_urscript.py [--ip 192.168.0.99] [--method socket|tool] [--dry-run]
  --dry-run prints the URScript that would be sent and does not touch the robot.

WARNING: each script replaces the program running on the robot. Do not run this while teleop_main.py (or any
other ur_rtde control client) is connected. The gripper moves.
"""
import argparse
import sys
import time

from robotiq_urscript import RobotiqURScript, build_script

parser = argparse.ArgumentParser()
parser.add_argument("--ip", default="192.168.0.99", help="UR5e IP")
parser.add_argument("--method", choices=["socket", "tool"], default="socket")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

if args.dry_run:
    for a in ("activate", "open", "close"):
        print(f"--- {a} ({args.method}) ---\n{build_script(a, args.method)}")
    sys.exit(0)

g = RobotiqURScript(args.ip, args.method)
ok = True
try:
    print(f"status ... position = {g.position()}")
    for name, fn in (("activate", g.activate), ("open", g.open), ("close", g.close), ("open", g.open)):
        code = fn()
        time.sleep(1.5)
        pos = g.position() if args.method == "socket" else None
        print(f"{name:8s} -> status {code} ({'sent' if code == 3 else 'gripper unreachable' if code == -1 else 'NO ANSWER from the robot'})"
              + (f", position = {pos}" if pos is not None else ""))
        ok &= code == 3
finally:
    g.close_connection()
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
