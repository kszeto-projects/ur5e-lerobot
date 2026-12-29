import logging
import math
from functools import cached_property

import numpy as np

from lerobot.lerobot_types import RobotAction
from lerobot.robots.ur5e_follower.ur5e_follower import JOINT_NAMES, _import_gripper
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..teleoperator import Teleoperator
from .config_ur3e_leader import UR3eLeaderConfig

logger = logging.getLogger(__name__)

TWO_PI = 2 * math.pi


class UR3eLeader(Teleoperator):
    """Universal Robots UR3e used as a hand-guided (freedrive) leader arm."""

    config_class = UR3eLeaderConfig
    name = "ur3e_leader"

    def __init__(self, config: UR3eLeaderConfig):
        super().__init__(config)
        self.config = config
        self._rtde_r = None
        self._rtde_c = None
        self._gripper = None
        self._gripper_cmd = 0.0
        self._offset = np.zeros(6)
        self.freedrive_on = False

    @cached_property
    def action_features(self) -> dict[str, type]:
        names = JOINT_NAMES + ["gripper"]
        return {f"{n}.pos": float for n in names}

    @cached_property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._rtde_r is not None and self._rtde_c is not None

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        import rtde_control
        import rtde_receive

        self._rtde_r = rtde_receive.RTDEReceiveInterface(self.config.ip)
        self._rtde_c = rtde_control.RTDEControlInterface(self.config.ip)
        if self.config.use_gripper:
            self._gripper = _import_gripper()()
            self._gripper.connect(self.config.ip)
            if not self._gripper.is_active():
                self._gripper.activate()
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    # ── freedrive ────────────────────────────────────────────────────────────
    @check_if_not_connected
    def set_freedrive(self, on: bool) -> None:
        if on and not self.freedrive_on:
            self._rtde_c.freedriveMode()
        elif not on and self.freedrive_on:
            self._rtde_c.endFreedriveMode()
        self.freedrive_on = on

    # ── joint mapping ────────────────────────────────────────────────────────
    @check_if_not_connected
    def get_joint_positions(self) -> list[float]:
        return list(self._rtde_r.getActualQ())

    @check_if_not_connected
    def get_digital_input_bits(self) -> int:
        """Controller digital inputs as a bit field (bits 0-7 DI, 8-15 CI, 16-17 TI); the foot pedal is on CI4."""
        return int(self._rtde_r.getActualDigitalInputBits())

    def align_to(self, follower_q: list[float], joint_limit: float = 6.1) -> None:
        """Set a per-joint offset (multiple of 2*pi) mapping each leader joint to the equivalent physical
        angle closest to the follower, while staying inside +-joint_limit (UR joints are +-2*pi).
        Needed because a joint can have accumulated several turns (e.g. wrist_3 reading -1630 rad)."""
        leader = np.array(self.get_joint_positions())
        k = np.round((np.array(follower_q) - leader) / TWO_PI)
        aligned = leader + k * TWO_PI
        while np.any(aligned > joint_limit):
            aligned = np.where(aligned > joint_limit, aligned - TWO_PI, aligned)
        while np.any(aligned < -joint_limit):
            aligned = np.where(aligned < -joint_limit, aligned + TWO_PI, aligned)
        self._offset = aligned - leader

    def set_gripper(self, value: float) -> None:
        """Gripper command 0 (open) .. 1 (closed), used when the leader has no gripper of its own."""
        self._gripper_cmd = float(np.clip(value, 0.0, 1.0))

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        q = np.array(self._rtde_r.getActualQ()) + self._offset
        action = {f"{n}.pos": float(v) for n, v in zip(JOINT_NAMES, q)}
        if self._gripper is not None:
            action["gripper.pos"] = self._gripper.get_current_position() / 255.0
        else:
            action["gripper.pos"] = self._gripper_cmd
        return action

    def send_feedback(self, feedback: dict) -> None:
        pass

    @check_if_not_connected
    def disconnect(self) -> None:
        if self.freedrive_on:
            self.set_freedrive(False)
        self._rtde_c.stopScript()
        self._rtde_c.disconnect()
        self._rtde_r.disconnect()
        self._rtde_c = self._rtde_r = None
        if self._gripper is not None:
            self._gripper.disconnect()
            self._gripper = None
        logger.info(f"{self} disconnected.")
