"""
Robotiq 2F gripper via pymodbus 3.x - diagnostic script.
"""
from pymodbus.client import ModbusTcpClient
import time

ROBOT_IP = "192.168.1.100"
PORT = 63352
SLAVE_ID = 9

client = ModbusTcpClient(host=ROBOT_IP, port=PORT)
client.connect()
print(f"Connected: {client.is_socket_open()}")

def read_regs(address, count):
    return client.read_holding_registers(address, count=count, device_id=SLAVE_ID)

def write_regs(address, values):
    return client.write_registers(address, values=values, device_id=SLAVE_ID)

print("\nReading gripper status registers...")
result = read_regs(2000, 3)
if result.isError():
    print(f"Error: {result}")
else:
    regs = result.registers
    print(f"  Raw registers: {[hex(r) for r in regs]}")
    gACT = bool((regs[0] >> 8) & 0x01)
    gSTA = (regs[0] >> 8) & 0x30
    gOBJ = (regs[0] >> 8) & 0xC0
    pos  = (regs[1] & 0xFF00) >> 8
    print(f"  gACT (activated):        {gACT}")
    print(f"  gSTA (activation status): {gSTA >> 4}  (3=fully activated)")
    print(f"  gOBJ (object status):     {gOBJ >> 6}  (3=at target)")
    print(f"  Current position:         {pos}  (0=open, 255=closed)")

print("\nResetting gripper...")
write_regs(1000, [0x0000, 0x0000, 0x0000])
time.sleep(0.5)

print("Activating gripper...")
write_regs(1000, [0x0100, 0x0000, 0x0000])
time.sleep(1.5)

result = read_regs(2000, 3)
if not result.isError():
    regs = result.registers
    gACT = bool((regs[0] >> 8) & 0x01)
    gSTA = (regs[0] >> 8) & 0x30
    print(f"  Post-activate: gACT={gACT}, gSTA={gSTA >> 4} (want 3)")

print("\nOpening (pos=0)...")
write_regs(1000, [0x0900, 0x0000, 0x0000])
time.sleep(2)

print("Closing (pos=255)...")
write_regs(1000, [0x0900, 0xFF00, 0xFF00])
time.sleep(2)

print("Opening again...")
write_regs(1000, [0x0900, 0x0000, 0xFF00])
time.sleep(2)

client.close()
print("Done.")
