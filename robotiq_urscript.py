"""
Robotiq 2F gripper control by sending URScript to the robot's primary interface (port 30002).

Use this when the Robotiq URCap socket (port 63352) is no longer reachable from the network (PolyScope X).
The script is executed ON the robot, so it can reach services that only listen on the robot's localhost.

Two ways to reach the gripper from inside the script (pick with `method`):
  "socket": the Robotiq URCap's text protocol on the robot's own localhost:63352 ("SET POS 255 SPE 128 ...").
            Needs the Robotiq URCap running on the controller. Also supports reading the position back.
  "tool":   Modbus RTU frames to the gripper through the tool communication interface (tool connector RS-485),
            via the tool serial socket on localhost:54321. Needs tool communication enabled / that socket present.

Results come back through RTDE output registers (`FEEDBACK_REG` = status code, `POSITION_REG` = gripper
position 0-255, readable with RTDEReceiveInterface.getOutputIntRegister): ur_rtde only supports reading
registers 12-19 and 36-43, so registers 18 and 19 are used.
  status: 1 = script started, 2 = gripper reachable, 3 = command sent, -1 = gripper not reachable

NOTE: a script sent to 30002 REPLACES whatever program is running on the robot, including ur_rtde's control
script. If an RTDEControlInterface is in use, call `rtde_c.reuploadScript()` afterwards (see `send_urscript`).
"""

import socket
import time

FEEDBACK_REG = 19
POSITION_REG = 18
SOCKET_NAME = "rq"


# ── Modbus RTU frames for the "tool" method (Robotiq 2F, slave id 9) ─────────
def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def _frame(payload: bytes) -> bytes:
    crc = crc16_modbus(payload)
    return payload + bytes([crc & 0xFF, crc >> 8])  # CRC is sent low byte first


def modbus_move_frame(position: int, speed: int = 128, force: int = 128) -> bytes:
    """Write the 3 output registers 0x03E8..: [rACT|rGTO, 0, 0, position, speed, force]."""
    clamp = lambda v: max(0, min(255, int(v)))
    return _frame(bytes([0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06, 0x09, 0x00, 0x00,
                         clamp(position), clamp(speed), clamp(force)]))


def modbus_activate_frame() -> bytes:
    return _frame(bytes([0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00]))


def modbus_reset_frame() -> bytes:
    return _frame(bytes([0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]))


# ── URScript builders ────────────────────────────────────────────────────────
def _socket_script(commands: list[str], read_position: bool, wait_s: float) -> str:
    sends = "\n".join(f'    socket_send_string("{c}\\n", "{SOCKET_NAME}")\n    ack = socket_read_string("{SOCKET_NAME}", "", "", False, 2)'
                      for c in commands)
    pos = ""
    if read_position:  # reply is "POS <n>\n"
        pos = (f'    socket_send_string("GET POS\\n", "{SOCKET_NAME}")\n'
               f'    p = socket_read_string("{SOCKET_NAME}", "", "", False, 2)\n'
               f'    write_output_integer_register({POSITION_REG}, to_num(str_sub(p, 4, str_len(p) - 4)))\n')
    return f'''def rq_cmd():
  write_output_integer_register({FEEDBACK_REG}, 1)
  if socket_open("127.0.0.1", 63352, "{SOCKET_NAME}"):
    write_output_integer_register({FEEDBACK_REG}, 2)
{sends}
    sleep({wait_s})
{pos}    write_output_integer_register({FEEDBACK_REG}, 3)
    socket_close("{SOCKET_NAME}")
  else:
    write_output_integer_register({FEEDBACK_REG}, -1)
  end
end
'''


def _tool_script(frames: list[bytes], wait_s: float) -> str:
    sends = "\n".join("    " + "\n    ".join(f'socket_send_byte({b}, "{SOCKET_NAME}")' for b in f) for f in frames)
    return f'''def rq_cmd():
  write_output_integer_register({FEEDBACK_REG}, 1)
  set_tool_voltage(24)
  set_tool_communication(True, 115200, 0, 1, 1.5, 3.5)
  sleep(0.5)
  if socket_open("127.0.0.1", 54321, "{SOCKET_NAME}"):
    write_output_integer_register({FEEDBACK_REG}, 2)
{sends}
    sleep({wait_s})
    write_output_integer_register({FEEDBACK_REG}, 3)
    socket_close("{SOCKET_NAME}")
  else:
    write_output_integer_register({FEEDBACK_REG}, -1)
  end
end
'''


def build_script(action: str, method: str = "socket", position: int = 255, speed: int = 128, force: int = 128,
                 wait_s: float = 1.0) -> str:
    """URScript for action = "activate" | "open" | "close" | "move" | "status" ("move" uses `position`)."""
    pos = {"open": 0, "close": 255, "move": position}.get(action)
    if method == "socket":
        cmds = {"activate": ["SET ACT 1"], "status": []}.get(
            action, [f"SET POS {pos} SPE {speed} FOR {force} GTO 1"] if pos is not None else [])
        return _socket_script(cmds, read_position=True, wait_s=wait_s)
    if method == "tool":
        frames = {"activate": [modbus_reset_frame(), modbus_activate_frame()], "status": []}.get(
            action, [modbus_move_frame(pos, speed, force)] if pos is not None else [])
        return _tool_script(frames, wait_s)
    raise ValueError(f"unknown method {method!r} (use 'socket' or 'tool')")


# ── sending ──────────────────────────────────────────────────────────────────
def send_urscript(ip: str, script: str, rtde_c=None) -> None:
    """Send a URScript program to the primary interface (port 30002). It replaces any running program."""
    with socket.create_connection((ip, 30002), timeout=3) as s:
        s.sendall(script.encode())
    if rtde_c is not None:
        time.sleep(0.5)
        rtde_c.reuploadScript()  # put ur_rtde's control script back


class RobotiqURScript:
    """open() / close() / move() / activate() / position() for a Robotiq 2F gripper, via URScript on port 30002."""

    def __init__(self, ip: str, method: str = "socket", speed: int = 128, force: int = 128, rtde_r=None, rtde_c=None):
        import rtde_receive

        self.ip, self.method, self.speed, self.force, self.rtde_c = ip, method, speed, force, rtde_c
        self._own_r = rtde_r is None
        self.rtde_r = rtde_r or rtde_receive.RTDEReceiveInterface(ip)

    def _run(self, action: str, position: int = 255, timeout: float = 8.0) -> int:
        """Send the script and wait for its status code (3 = sent, -1 = gripper unreachable, 0 = no answer)."""
        self.rtde_r.getOutputIntRegister(FEEDBACK_REG)  # make sure the register is subscribed
        script = build_script(action, self.method, position, self.speed, self.force)
        send_urscript(self.ip, script, self.rtde_c)
        t0 = time.time()
        while time.time() - t0 < timeout:
            status = self.rtde_r.getOutputIntRegister(FEEDBACK_REG)
            if status in (3, -1):
                return status
            time.sleep(0.05)
        return 0

    def activate(self) -> int:
        return self._run("activate")

    def open(self) -> int:
        return self._run("open")

    def close(self) -> int:
        return self._run("close")

    def move(self, position: int) -> int:
        return self._run("move", position)

    def position(self) -> int | None:
        """Gripper position 0 (open) .. 255 (closed); "socket" method only."""
        if self._run("status") != 3:
            return None
        return int(self.rtde_r.getOutputIntRegister(POSITION_REG))

    def close_connection(self) -> None:
        if self._own_r:
            self.rtde_r.disconnect()
