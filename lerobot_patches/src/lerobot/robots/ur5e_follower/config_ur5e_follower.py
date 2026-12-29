from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("ur5e_follower")
@dataclass
class UR5eFollowerConfig(RobotConfig):
    """UR5e follower arm (RTDE) with an optional Robotiq 2F gripper and cameras.

    Joint positions are in radians (UR native units); the gripper is normalised to 0 (open) .. 1 (closed).
    """

    ip: str = "192.168.0.99"

    # Robotiq 2F gripper via the URCap text protocol (port 63352 on the controller).
    use_gripper: bool = True
    gripper_speed: int = 128  # 0-255
    gripper_force: int = 128  # 0-255
    # How far the gripper may open, as a fraction of its physical travel (0 = fully open, 1 = fully closed).
    # "Open" commands go to this position (0.5 = half open); "close" still closes all the way.
    # The logical gripper value (0 open .. 1 closed) used by the pedal, observations and recorded
    # actions is rescaled to the allowed range, so open = 0.0 and closed = 1.0 stay unchanged.
    gripper_open_pos: float = 0.0  # default: open fully; teleop_main.py sets it from --gripper-open-pct

    # servoJ parameters used by `send_action` (streaming joint targets at control rate).
    control_hz: float = 30.0
    servo_speed: float = 0.5  # rad/s (unused by servoJ itself, kept for moveJ alignment)
    servo_acceleration: float = 0.5  # rad/s^2
    servo_lookahead_time: float = 0.1  # s, 0.03-0.2
    servo_gain: float = 300.0  # 100-2000

    # Safety: max joint step (rad) per `send_action` call relative to the present joint position.
    # With 30 Hz this is ~1.5 rad/s. Set to None to disable (not recommended).
    max_relative_target: float | None = 0.05

    # Hard joint limit applied to commanded targets (UR joints are +-2*pi).
    joint_limit: float = 6.1

    cameras: dict[str, CameraConfig] = field(default_factory=dict)
