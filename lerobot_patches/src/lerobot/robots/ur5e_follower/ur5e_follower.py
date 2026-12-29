import logging
import math
import sys
import time
from functools import cached_property
from pathlib import Path

import numpy as np

from lerobot.cameras import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..robot import Robot
from .config_ur5e_follower import UR5eFollowerConfig

logger = logging.getLogger(__name__)

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]


def _import_gripper():
    """`robotiq_gripper.py` lives in the project root (next to teleop_freedrive.py)."""
    try:
        from robotiq_gripper import RobotiqGripper
    except ImportError:
        for parent in Path(__file__).resolve().parents:
            if (parent / "robotiq_gripper.py").is_file():
                sys.path.insert(0, str(parent))
                break
        from robotiq_gripper import RobotiqGripper
    return RobotiqGripper


class UR5eFollower(Robot):
    """Universal Robots UR5e follower driven through ur_rtde (joint-space servoing)."""

    config_class = UR5eFollowerConfig
    name = "ur5e_follower"

    def __init__(self, config: UR5eFollowerConfig):
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        self._rtde_r = None
        self._rtde_c = None
        self._gripper = None
        self._last_frames: dict[str, np.ndarray] = {}
        self._stale_cameras: set[str] = set()
        self._last_gripper_cmd: float | None = None

    # ── features ─────────────────────────────────────────────────────────────
    @property
    def _motors_ft(self) -> dict[str, type]:
        names = JOINT_NAMES + (["gripper"] if self.config.use_gripper else [])
        return {f"{n}.pos": float for n in names}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {k: (cam.height, cam.width, 3) for k, cam in self.cameras.items()}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    # ── connection ───────────────────────────────────────────────────────────
    @property
    def is_connected(self) -> bool:
        return (
            self._rtde_r is not None
            and self._rtde_c is not None
            and all(cam.is_connected for cam in self.cameras.values())
        )

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        import rtde_control
        import rtde_receive

        self._rtde_r = rtde_receive.RTDEReceiveInterface(self.config.ip)
        # Requires Remote Control enabled on the pendant and no program running.
        self._rtde_c = rtde_control.RTDEControlInterface(self.config.ip)

        if self.config.use_gripper:
            self._gripper = _import_gripper()()
            try:
                self._gripper.connect(self.config.ip)
            except OSError as e:
                self._rtde_c.stopScript()  # also stop ur_rtde's script on the robot, or it keeps running there
                self._rtde_c.disconnect()
                self._rtde_r.disconnect()
                self._rtde_c = self._rtde_r = None
                raise RuntimeError(
                    f"Cannot reach the Robotiq gripper on {self.config.ip}:{self._gripper.PORT} ({e}). "
                    "The Robotiq URCap socket is not answering: check the URCap is installed and the gripper "
                    "is powered/connected (pendant: Installation -> URCaps -> Robotiq), or run without the gripper."
                ) from e
            if not self._gripper.is_active():
                self._gripper.activate()
            self._last_gripper_cmd = self._gripper_pos()  # so following never sends a spurious gripper command
            o = self.config.gripper_open_pos
            if self._gripper.get_current_position() / 255.0 < o - 0.02:
                # more open than allowed: bring it to the open limit now
                self._gripper.move(self._gripper_phys(0.0), self.config.gripper_speed, self.config.gripper_force)
                self._last_gripper_cmd = 0.0

        for cam in self.cameras.values():
            cam.connect()
        self.configure()
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return True  # UR joint encoders are absolute

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    # ── state helpers ────────────────────────────────────────────────────────
    @check_if_not_connected
    def get_joint_positions(self) -> list[float]:
        return list(self._rtde_r.getActualQ())

    def _gripper_pos(self) -> float:
        """Measured gripper position in logical units: 0 = open (to the configured limit) .. 1 = closed."""
        phys = self._gripper.get_current_position() / 255.0
        o = self.config.gripper_open_pos
        return float(np.clip((phys - o) / (1.0 - o), 0.0, 1.0)) if o < 1.0 else 1.0

    def _gripper_phys(self, logical: float) -> int:
        o = self.config.gripper_open_pos
        return int(round((o + logical * (1.0 - o)) * 255))

    # ── observation / action ─────────────────────────────────────────────────
    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs: dict = {f"{n}.pos": float(q) for n, q in zip(JOINT_NAMES, self._rtde_r.getActualQ())}
        if self.config.use_gripper:
            obs["gripper.pos"] = float(self._gripper_pos())
        for key, cam in self.cameras.items():
            try:
                self._last_frames[key] = cam.read_latest()
                if key in self._stale_cameras:
                    self._stale_cameras.discard(key)
                    logger.warning(f"{key} camera recovered")
            except (TimeoutError, RuntimeError) as e:
                # A late camera frame must not stop the arm: reuse the last good frame (warn once per stall).
                if key not in self._last_frames:
                    raise
                if key not in self._stale_cameras:
                    self._stale_cameras.add(key)
                    logger.warning(f"{key} camera stalled, reusing the last frame ({e})")
            obs[key] = self._last_frames[key]
        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Stream a joint target (rad) with servoJ. The step is clipped to `max_relative_target`
        and to `joint_limit`. Returns the action actually sent."""
        present = np.array(self._rtde_r.getActualQ())
        target = np.array([action[f"{n}.pos"] for n in JOINT_NAMES], dtype=float)

        if self.config.max_relative_target is not None:
            target = present + np.clip(target - present, -self.config.max_relative_target, self.config.max_relative_target)
        target = np.clip(target, -self.config.joint_limit, self.config.joint_limit)

        dt = 1.0 / self.config.control_hz
        self._rtde_c.servoJ(
            target.tolist(),
            self.config.servo_speed,
            self.config.servo_acceleration,
            dt,
            self.config.servo_lookahead_time,
            self.config.servo_gain,
        )

        sent = {f"{n}.pos": float(v) for n, v in zip(JOINT_NAMES, target)}
        if self.config.use_gripper and "gripper.pos" in action:
            sent["gripper.pos"] = self.set_gripper(action["gripper.pos"])
        return sent

    @check_if_not_connected
    def set_gripper(self, pos: float) -> float:
        """Command the Robotiq gripper: 0 = open (to config.gripper_open_pos) .. 1 = closed. Only sends when the command changes.
        Returns the (clipped) command. No-op if the gripper is disabled."""
        pos = float(np.clip(pos, 0.0, 1.0))
        if not self.config.use_gripper:
            return pos
        if self._last_gripper_cmd is None or abs(pos - self._last_gripper_cmd) > 1.0 / 255:
            self._gripper.move(self._gripper_phys(pos), self.config.gripper_speed, self.config.gripper_force)
            self._last_gripper_cmd = pos
        return pos

    @check_if_not_connected
    def get_gripper(self) -> float:
        """Measured gripper position, 0 = open (to config.gripper_open_pos) .. 1 = closed."""
        return float(self._gripper_pos())

    @check_if_not_connected
    def move_to(self, joints: list[float], speed: float = 0.2, acceleration: float = 0.3) -> bool:
        """Blocking, slow joint move (moveJ) used to align the follower before streaming."""
        return bool(self._rtde_c.moveJ(list(joints), speed, acceleration))

    @check_if_not_connected
    def stop(self) -> None:
        self._rtde_c.servoStop()

    @check_if_not_connected
    def disconnect(self) -> None:
        try:
            self._rtde_c.servoStop()
        except Exception:  # nosec B110
            pass
        self._rtde_c.stopScript()
        self._rtde_c.disconnect()
        self._rtde_r.disconnect()
        self._rtde_c = self._rtde_r = None
        if self._gripper is not None:
            self._gripper.disconnect()
            self._gripper = None
        for cam in self.cameras.values():
            cam.disconnect()
        logger.info(f"{self} disconnected.")
