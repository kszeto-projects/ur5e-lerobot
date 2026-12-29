from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("ur3e_leader")
@dataclass
class UR3eLeaderConfig(TeleoperatorConfig):
    """UR3e leader arm: hand-guided in freedrive; its joint angles are the action.

    Actions are in radians (same joint names as the UR5e follower) and the gripper is 0 (open) .. 1 (closed).
    """

    ip: str = "192.168.0.111"

    # Optional Robotiq gripper on the leader. If False, the gripper command is set via `set_gripper()`.
    use_gripper: bool = False
