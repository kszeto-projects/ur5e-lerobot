"""RTDE connection test for Universal Robots UR3 / UR5 arms.

Usage:
    python test_connection.py ur5
    python test_connection.py ur3
    python test_connection.py ur5 --ip 192.168.1.100
    python test_connection.py ur3 --no-control   # receive-only, no control script upload
"""
import argparse
import sys

import rtde_control
import rtde_receive

ROBOTS = {
    "ur3": {"name": "UR3", "ip": "192.168.0.111"},
    "ur5": {"name": "UR5", "ip": "192.168.0.99"},
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Test RTDE connection to a UR3 or UR5.")
    parser.add_argument("robot", nargs="?", default="ur5", choices=sorted(ROBOTS))
    parser.add_argument("--ip", help="override the default IP for the selected robot")
    parser.add_argument("--no-control", action="store_true", help="skip RTDEControlInterface test")
    args = parser.parse_args()

    name = ROBOTS[args.robot]["name"]
    ip = args.ip or ROBOTS[args.robot]["ip"]
    ok = True

    print(f"Connecting to {name} at {ip}...")

    try:
        rtde_r = rtde_receive.RTDEReceiveInterface(ip)
        print("RTDEReceiveInterface connected OK")

        joints = rtde_r.getActualQ()
        print(f"Joint positions (rad): {[round(j, 4) for j in joints]}")

        tcp = rtde_r.getActualTCPPose()
        print(f"TCP pose (m/rad):      {[round(v, 4) for v in tcp]}")

        safety = rtde_r.getSafetyMode()
        print(f"Safety mode:           {safety}  (1=normal)")

        rtde_r.disconnect()
        print("RTDEReceiveInterface disconnected")
    except Exception as e:
        ok = False
        print(f"RTDEReceiveInterface FAILED: {e}")

    if not args.no_control:
        try:
            rtde_c = rtde_control.RTDEControlInterface(ip)
            print("RTDEControlInterface connected OK")
            rtde_c.disconnect()
            print("RTDEControlInterface disconnected")
        except Exception as e:
            ok = False
            print(f"RTDEControlInterface FAILED: {e}")
            print("  -> Make sure Remote Control is enabled on the pendant:")
            print("     Settings -> System -> Remote Control -> Enable")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
