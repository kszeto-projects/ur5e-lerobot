#!/usr/bin/env python
"""Run a fine-tuned SmolVLA checkpoint on the UR5e follower (or offline against recorded episodes).

The UR5e is driven through LeRobot's `ur5e_follower` robot class (RTDE servoJ + Robotiq 2F), the same
class that recorded the training data, so observations and actions use identical units:
joints in radians, gripper 0 = open .. 1 = closed.

Modes
-----
offline   No robot. Feeds frames of recorded episodes through the exact live inference path and
          compares predicted actions with the recorded ones. Use it to validate a checkpoint.

    python inference/run_smolvla_ur5e.py offline \
        --checkpoint outputs/ur5e_grasp_smolvla/checkpoints/last/pretrained_model \
        --dataset bundle/remote_training/ur5e_pitcher_snapshot_21ep --episodes 0 5

robot     Live control. Safety layers: start-pose check, joint-space box from the training data,
          per-tick step limit (servoJ), fixed duration, confirmation prompt, Ctrl-C stops the arm.
          --dry-run runs inference on live observations but never commands the arm.

    python inference/run_smolvla_ur5e.py robot \
        --checkpoint outputs/ur5e_grasp_smolvla/checkpoints/last/pretrained_model \
        --task "grasp the clear pitcher" \
        --overhead opencv:0 --wrist opencv:2 --dry-run
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from lerobot.common.control_utils import predict_action
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

# Order of the state/action vectors in the dataset (and therefore in the policy).
MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper"]
STATE_KEY, IMG_PREFIX = "observation.state", "observation.images."
CAMERAS = ("overhead", "wrist")  # robot camera names == dataset camera names; the checkpoint renames them

log = logging.getLogger("smolvla_ur5e")


# ── policy ──────────────────────────────────────────────────────────────────────────────────────
class PolicyRunner:
    """Checkpoint + its saved pre/post-processors (camera renaming, normalisation, tokenisation)."""

    def __init__(self, checkpoint: Path, device: str, n_action_steps: int | None):
        self.device = torch.device(device)
        config = PreTrainedConfig.from_pretrained(str(checkpoint))
        config.device = self.device.type  # checkpoint was saved with device=cuda; allow CPU-only machines
        config.load_vlm_weights = False  # the checkpoint holds every weight; don't fetch the 1 GB backbone again
        self.policy = SmolVLAPolicy.from_pretrained(str(checkpoint), config=config)
        if n_action_steps:
            if not 1 <= n_action_steps <= self.policy.config.chunk_size:
                raise ValueError(f"--n-action-steps must be in 1..{self.policy.config.chunk_size}")
            self.policy.config.n_action_steps = n_action_steps
        self.policy.to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": self.device.type}},
        )
        stats = load_file(str(next(checkpoint.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))))
        self.state_min, self.state_max = stats[f"{STATE_KEY}.min"].numpy(), stats[f"{STATE_KEY}.max"].numpy()
        self.action_min, self.action_max = stats["action.min"].numpy(), stats["action.max"].numpy()
        self.reset()

    def reset(self) -> None:
        self.policy.reset()  # empties the action-chunk queue
        self.pre.reset()
        self.post.reset()

    def __call__(self, state: np.ndarray, images: dict[str, np.ndarray], task: str) -> tuple[np.ndarray, float]:
        """state: (7,) float32; images: name -> HxWx3 uint8 RGB. Returns ((7,) action, inference seconds)."""
        obs = {STATE_KEY: state.astype(np.float32)}
        obs.update({IMG_PREFIX + k: v for k, v in images.items()})
        t = time.perf_counter()
        action = predict_action(obs, self.policy, self.device, self.pre, self.post,
                                use_amp=False, task=task, robot_type="ur5e_follower")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return action.squeeze(0).float().cpu().numpy(), time.perf_counter() - t


# ── offline validation ──────────────────────────────────────────────────────────────────────────
def run_offline(args: argparse.Namespace) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    runner = PolicyRunner(args.checkpoint, args.device, args.n_action_steps)
    for ep in args.episodes:
        ds = LeRobotDataset("local/eval", root=args.dataset, episodes=[ep])
        n = len(ds) if args.max_frames is None else min(len(ds), args.max_frames)
        runner.reset()
        pred, true, lat = [], [], []
        for i in range(n):
            s = ds[i]
            images = {c: (s[IMG_PREFIX + c] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy() for c in CAMERAS}
            a, dt = runner(s[STATE_KEY].numpy(), images, args.task or s["task"])
            pred.append(a), true.append(s["action"].numpy()), lat.append(dt)
        pred, true, lat = np.stack(pred), np.stack(true), np.array(lat)
        err = np.abs(pred[:, :6] - true[:, :6])
        grip_ok = ((pred[:, 6] > 0.5) == (true[:, 6] > 0.5)).mean()
        replan = lat[lat > np.median(lat) * 5] if len(lat) > 1 else lat
        print(f"\nepisode {ep}: {n} frames, task='{args.task or s['task']}'")
        print("  joint |pred-recorded| mean (rad):", np.round(err.mean(0), 4), " max:", np.round(err.max(0), 3))
        print(f"  gripper open/closed agreement: {grip_ok:.1%}")
        print(f"  latency: chunk inference {np.median(replan) * 1000:.0f} ms (every "
              f"{runner.policy.config.n_action_steps} steps), queued step {np.median(lat) * 1000:.1f} ms")


# ── live robot ──────────────────────────────────────────────────────────────────────────────────
def camera_config(spec: str, fps: int):
    """Camera at the dataset's 640x480 RGB. Spec: 'opencv:0', 'opencv:/dev/video4', 'realsense:<serial>',
    optionally followed by ',key=value' options of the LeRobot camera config, e.g.
    'realsense:123456789012,exposure=150,white_balance=4600' (use the same values as during recording)."""
    head, *opts = spec.split(",")
    kind, _, ident = head.partition(":")
    extra = {}
    for opt in opts:
        k, _, v = opt.partition("=")
        extra[k.strip()] = int(v) if v.strip().lstrip("-").isdigit() else v.strip()
    if kind == "opencv":
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

        return OpenCVCameraConfig(index_or_path=int(ident) if ident.isdigit() else Path(ident),
                                  fps=fps, width=640, height=480, **extra)
    if kind == "realsense":
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig

        # colour only: the dataset has no depth stream
        return RealSenseCameraConfig(serial_number_or_name=ident, fps=fps, width=640, height=480,
                                     use_depth=False, **extra)
    raise ValueError(f"camera spec must be opencv:<index|path> or realsense:<serial>[,key=value...], got {spec!r}")


def run_robot(args: argparse.Namespace) -> None:
    from lerobot.robots.ur5e_follower import UR5eFollower, UR5eFollowerConfig

    runner = PolicyRunner(args.checkpoint, args.device, args.n_action_steps)
    # Joint-space safety box: what the robot visited in training, plus a margin.
    lo = runner.action_min[:6] - args.box_margin
    hi = runner.action_max[:6] + args.box_margin

    # Warm up CUDA kernels / tokenizer before touching the robot, so the first live tick is not slow.
    dummy = {c: np.zeros((480, 640, 3), np.uint8) for c in CAMERAS}
    for _ in range(2):
        runner(runner.state_min.copy(), dummy, args.task)
    runner.reset()

    robot = UR5eFollower(UR5eFollowerConfig(
        ip=args.ip,
        use_gripper=not args.no_gripper,
        gripper_open_pos=args.gripper_open_pct / 100.0,
        control_hz=args.fps,
        max_relative_target=args.max_step,
        cameras={"overhead": camera_config(args.overhead, args.fps), "wrist": camera_config(args.wrist, args.fps)},
    ))

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    robot.connect()
    try:
        q = np.array(robot.get_joint_positions())
        log.info("current joints (rad): %s", np.round(q, 3).tolist())

        if args.home is not None:
            home = np.array(args.home, dtype=float)
            log.info("home pose  (rad): %s  (max move %.2f rad)", np.round(home, 3).tolist(), np.abs(home - q).max())
            if not args.dry_run and confirm("Move to the home pose with a slow moveJ?"):
                robot.move_to(home.tolist(), speed=0.2, acceleration=0.3)
                q = np.array(robot.get_joint_positions())

        outside = (q < runner.state_min[:6] - args.box_margin) | (q > runner.state_max[:6] + args.box_margin)
        if outside.any():
            names = [MOTOR_NAMES[i] for i in np.flatnonzero(outside)]
            msg = f"start pose is outside the training data range on {names}; the policy has never seen this."
            if not args.force:
                raise SystemExit(msg + " Move the arm (or pass --home) and retry, or use --force.")
            log.warning(msg)

        mode = "DRY RUN (arm will NOT move)" if args.dry_run else "LIVE (arm WILL move)"
        if not confirm(f"{mode}: task='{args.task}', {args.duration:.0f}s. Hand on the e-stop. Start?"):
            return

        period = 1.0 / args.fps
        t_end = time.perf_counter() + args.duration
        n, overruns, clipped, max_lat = 0, 0, 0, 0.0
        while not stop["flag"] and time.perf_counter() < t_end:
            t0 = time.perf_counter()
            obs = robot.get_observation()
            state = np.array([obs[f"{m}.pos"] for m in MOTOR_NAMES[: 6 if args.no_gripper else 7]], np.float32)
            if args.no_gripper:
                state = np.append(state, 0.0).astype(np.float32)
            action, lat = runner(state, {c: obs[c] for c in CAMERAS}, args.task)
            max_lat = max(max_lat, lat)

            joints = np.clip(action[:6], lo, hi)
            clipped += int(not np.allclose(joints, action[:6]))
            grip = 1.0 if action[6] > 0.5 else 0.0  # training data is binary; avoids re-commanding every tick
            cmd = {f"{m}.pos": float(v) for m, v in zip(MOTOR_NAMES, [*joints, grip])}

            if not args.dry_run:
                robot.send_action(cmd)
            if n % args.fps == 0 or args.dry_run and n % 5 == 0:
                log.info("t=%5.1fs  q=%s  target=%s  grip=%.0f  infer=%3.0fms", n * period,
                         np.round(state[:6], 3).tolist(), np.round(joints, 3).tolist(), grip, lat * 1000)

            n += 1
            spare = period - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)
            else:
                overruns += 1
        log.info("stopped after %d ticks (%.1fs): %d overran %.0f ms, %d clipped to the safety box, "
                 "worst inference %.0f ms", n, n * period, overruns, period * 1000, clipped, max_lat * 1000)
    finally:
        try:
            robot.stop()
        finally:
            robot.disconnect()


def confirm(question: str) -> bool:
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


# ── cli ─────────────────────────────────────────────────────────────────────────────────────────
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--checkpoint", type=Path, required=True, help=".../checkpoints/<step>/pretrained_model")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--n-action-steps", type=int, default=None,
                        help="actions executed per predicted chunk (1..50, default from checkpoint: 50). "
                             "Lower = re-plans more often, reacts faster, costs more inference.")

    off = sub.add_parser("offline", parents=[common], help="compare predictions with recorded episodes")
    off.add_argument("--dataset", type=Path, required=True)
    off.add_argument("--episodes", type=int, nargs="+", default=[0])
    off.add_argument("--task", default=None, help="override the episode's task string")
    off.add_argument("--max-frames", type=int, default=None)

    rob = sub.add_parser("robot", parents=[common], help="run on the UR5e")
    rob.add_argument("--task", required=True, help='e.g. "grasp the clear pitcher" (must match training text)')
    rob.add_argument("--overhead", required=True,
                     help="realsense:<serial>[,exposure=N,gain=N,white_balance=N] or opencv:<index|path>")
    rob.add_argument("--wrist", required=True, help="opencv:<index|path> or realsense:<serial>")
    rob.add_argument("--ip", default="192.168.0.99")
    rob.add_argument("--fps", type=int, default=30, help="control rate; must match the dataset (30)")
    rob.add_argument("--duration", type=float, default=30.0, help="seconds before the run stops by itself")
    rob.add_argument("--max-step", type=float, default=0.05, help="max joint change per tick (rad); 0.05 @30Hz = 1.5 rad/s")
    rob.add_argument("--box-margin", type=float, default=0.10, help="rad allowed beyond the training joint range")
    rob.add_argument("--gripper-open-pct", type=float, default=0.0,
                     help="must match the value used while recording (teleop_main.py --gripper-open-pct)")
    rob.add_argument("--home", type=float, nargs=6, default=None, metavar="RAD",
                     help="optional start pose; moved to slowly after confirmation")
    rob.add_argument("--no-gripper", action="store_true")
    rob.add_argument("--dry-run", action="store_true", help="run inference on live data, never command the arm")
    rob.add_argument("--force", action="store_true", help="allow a start pose outside the training range")

    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    run_offline(args) if args.mode == "offline" else run_robot(args)


if __name__ == "__main__":
    sys.exit(main())
