"""Scan Modbus slave/device IDs and register addresses to find the gripper."""
from pymodbus.client import ModbusTcpClient
import time

ROBOT_IP = "192.168.1.100"

for port in [63352, 502]:
    print(f"\n--- Scanning port {port} ---")
    client = ModbusTcpClient(host=ROBOT_IP, port=port, timeout=1)
    client.connect()
    if not client.is_socket_open():
        print("Could not connect")
        continue

    for device_id in [0, 1, 2, 9, 11, 16, 85, 255]:
        for address in [0, 1000, 2000]:
            try:
                result = client.read_holding_registers(address, count=3, device_id=device_id)
                if not result.isError():
                    print(f"  device_id={device_id:3d}  address={address:5d}  regs={[hex(r) for r in result.registers]}")
            except Exception:
                pass
            time.sleep(0.05)

    client.close()
