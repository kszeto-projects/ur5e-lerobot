import socket

ROBOT_IP = "192.168.1.100"

ports_to_check = {
    63352: "Robotiq Modbus TCP (standard)",
    502:   "Modbus TCP (generic)",
    54321: "UR Dashboard",
    29999: "UR Dashboard alt",
    30001: "UR Primary interface",
    30002: "UR Secondary interface",
    30003: "UR Realtime interface",
    30004: "RTDE",
}

print(f"Checking open ports on {ROBOT_IP}...\n")
for port, desc in ports_to_check.items():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1.0)
    result = sock.connect_ex((ROBOT_IP, port))
    status = "OPEN" if result == 0 else "closed"
    print(f"  {port:5d}  {status:6}  {desc}")
    sock.close()
