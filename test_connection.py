import rtde_receive
import rtde_control

ROBOT_IP = "192.168.1.100"

print(f"Connecting to UR5e at {ROBOT_IP}...")

try:
    rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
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
    print(f"RTDEReceiveInterface FAILED: {e}")

try:
    rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
    print("RTDEControlInterface connected OK")
    rtde_c.disconnect()
    print("RTDEControlInterface disconnected")

except Exception as e:
    print(f"RTDEControlInterface FAILED: {e}")
    print("  -> Make sure Remote Control is enabled on the pendant:")
    print("     Settings -> System -> Remote Control -> Enable")
