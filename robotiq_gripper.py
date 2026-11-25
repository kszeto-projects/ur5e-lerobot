"""
Robotiq 2F-85 / 2F-140 gripper control via the Robotiq URCap text protocol.
Connects to port 63352 on the UR controller and sends ASCII GET/SET commands.
"""
import socket
import threading
import time


class RobotiqGripper:
    PORT = 63352

    def __init__(self):
        self._sock = None
        self._lock = threading.Lock()

    def connect(self, ip: str, port: int = PORT):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(5.0)
        self._sock.connect((ip, port))
        print(f"Gripper connected to {ip}:{port}")

    def disconnect(self):
        if self._sock:
            self._sock.close()
            self._sock = None

    def _send(self, cmd: str) -> str:
        with self._lock:
            self._sock.sendall((cmd + "\n").encode())
            return self._sock.recv(1024).decode().strip()

    def get_var(self, var: str) -> int:
        response = self._send(f"GET {var}")
        # Response format: "VAR value"
        parts = response.split()
        if len(parts) >= 2 and parts[0] == var:
            return int(parts[1])
        raise RuntimeError(f"Unexpected response: {response!r}")

    def set_var(self, var: str, value: int) -> bool:
        response = self._send(f"SET {var} {value}")
        return response == "ack"

    def activate(self, auto_calibrate: bool = False):
        if self.get_var("STA") == 3:
            print("Gripper already activated")
        else:
            # Reset
            self.set_var("ACT", 0)
            time.sleep(0.1)
            while self.get_var("ACT") != 0 or self.get_var("STA") != 0:
                time.sleep(0.01)

            # Activate
            self.set_var("ACT", 1)
            time.sleep(1.0)
            while self.get_var("ACT") != 1 or self.get_var("STA") != 3:
                time.sleep(0.01)
            print("Gripper activated")

        if auto_calibrate:
            self.move_and_wait_for_pos(0, 64, 1)
            self.move_and_wait_for_pos(255, 64, 1)
            print("Gripper auto-calibrated")

    def move(self, position: int, speed: int = 128, force: int = 128):
        """position: 0=open, 255=closed. speed/force: 0-255."""
        position = max(0, min(255, position))
        speed    = max(0, min(255, speed))
        force    = max(0, min(255, force))
        self._send(f"SET POS {position} SPE {speed} FOR {force} GTO 1")

    def move_and_wait_for_pos(self, position: int, speed: int = 128,
                               force: int = 128, timeout: float = 5.0):
        self.move(position, speed, force)
        t0 = time.time()
        while time.time() - t0 < timeout:
            obj = self.get_var("OBJ")
            # 0=moving, 1=stopped outer, 2=stopped inner, 3=at target
            if obj in (1, 2, 3):
                return
            time.sleep(0.05)

    def get_current_position(self) -> int:
        """Returns current position 0-255."""
        return self.get_var("POS")

    def is_active(self) -> bool:
        return self.get_var("STA") == 3

    def open(self, speed: int = 128, force: int = 128):
        self.move_and_wait_for_pos(0, speed, force)

    def close(self, speed: int = 128, force: int = 128):
        self.move_and_wait_for_pos(255, speed, force)
