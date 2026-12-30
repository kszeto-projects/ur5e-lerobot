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
        --side opencv:0 --wrist opencv:2 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import select
import termios
import tty
import logging
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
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
CAMERAS = ("side", "wrist")  # robot camera names == dataset camera names; the checkpoint renames them
# The fixed camera used to be called "overhead", then "external"; checkpoints and datasets made before the rename
# to "side" still use those names.
LEGACY_SIDE_NAMES = ("external", "overhead")


def checkpoint_camera_aliases(checkpoint: Path) -> dict[str, str]:
    """Live camera name -> the name this checkpoint was trained with (its saved preprocessor renames that to camera1/2)."""
    txt = (Path(checkpoint) / "policy_preprocessor.json").read_text()
    if f"{IMG_PREFIX}side" in txt:
        return {}
    for old in LEGACY_SIDE_NAMES:
        if f"{IMG_PREFIX}{old}" in txt:
            return {"side": old}
    return {}


def dataset_camera_key(sample: dict, cam: str) -> str:
    """Key of camera `cam` in a dataset sample, falling back to the legacy names of the fixed camera."""
    if IMG_PREFIX + cam in sample or cam != "side":
        return IMG_PREFIX + cam
    return next((IMG_PREFIX + old for old in LEGACY_SIDE_NAMES if IMG_PREFIX + old in sample), IMG_PREFIX + cam)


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
        self.cam_alias = checkpoint_camera_aliases(Path(checkpoint))
        self.reset()

    def set_speed(self, num_steps: int | None, bf16: bool) -> None:
        """Faster chunks: fewer flow-matching denoising steps (config default 10) and bf16 autocast on CUDA.
        Measured on the Orin: 880 ms -> 321 ms with 3 steps + bf16, chunk differs by ~0.003 rad."""
        self.bf16 = bf16 and self.device.type == "cuda"
        if num_steps:
            self.policy.config.num_steps = num_steps
            if hasattr(self.policy.model, "config"):
                self.policy.model.config.num_steps = num_steps

    def reset(self) -> None:
        self.policy.reset()  # empties the action-chunk queue
        self.pre.reset()
        self.post.reset()

    def __call__(self, state: np.ndarray, images: dict[str, np.ndarray], task: str) -> tuple[np.ndarray, float]:
        """state: (7,) float32; images: name -> HxWx3 uint8 RGB. Returns ((7,) action, inference seconds)."""
        obs = {STATE_KEY: state.astype(np.float32)}
        obs.update({IMG_PREFIX + self.cam_alias.get(k, k): v for k, v in images.items()})
        t = time.perf_counter()
        action = predict_action(obs, self.policy, self.device, self.pre, self.post,
                                use_amp=False, task=task, robot_type="ur5e_follower")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return action.squeeze(0).float().cpu().numpy(), time.perf_counter() - t


    def predict_chunk(self, state: np.ndarray, images: dict[str, np.ndarray], task: str) -> tuple[np.ndarray, float]:
        """Whole action chunk (n_action_steps, 7), un-normalised, plus inference seconds."""
        from lerobot.policies import prepare_observation_for_inference

        obs = {STATE_KEY: state.astype(np.float32)}
        obs.update({IMG_PREFIX + self.cam_alias.get(k, k): v for k, v in images.items()})
        t = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(self, "bf16", False)):
            batch = self.pre(prepare_observation_for_inference(obs, self.device, task, "ur5e_follower"))
            chunk = self.policy.predict_action_chunk(batch)[:, : self.policy.config.n_action_steps]
            chunk = self.post(chunk)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return chunk.squeeze(0).float().cpu().numpy(), time.perf_counter() - t


class AsyncChunks:
    """Plans the next action chunk in a background thread while the arm executes the current one, so the
    arm no longer stops for every inference. Chunks are aligned in time (actions that went by while the
    model was thinking are dropped) and cross-faded over `blend` steps to avoid a jump at the seam."""

    def __init__(self, runner: "PolicyRunner", task: str, fps: int, blend: int):
        self.runner, self.task, self.fps, self.blend = runner, task, fps, blend
        self.queue: deque[np.ndarray] = deque()
        self.thread: threading.Thread | None = None
        self.result = None  # (chunk, latency, tick_of_observation)
        self.lat = 1.0  # seconds, updated from the real latency
        self.last = None  # last action handed out
        self.raw_grip_max = 0.0

    def _work(self, state, images, tick):
        chunk, lat = self.runner.predict_chunk(state, images, self.task)
        self.result = (chunk, lat, tick)

    def step(self, tick: int, state: np.ndarray, images: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        """Next 7-dim action for this tick, and the latest chunk latency (s)."""
        if self.result is not None:  # a background chunk is ready: align and merge it
            chunk, lat, t_obs = self.result
            self.result, self.thread, self.lat = None, None, lat
            new = list(chunk[min(tick - t_obs, len(chunk) - 1):])
            for i in range(min(len(self.queue), self.blend, len(new))):
                w = (i + 1) / (self.blend + 1)
                new[i] = (1 - w) * self.queue[i] + w * new[i]
            self.queue = deque(new)
        if not self.queue and self.thread is None and self.last is None:  # very first chunk: wait for it
            self._work(state, images, tick)
            return self.step(tick, state, images)
        trigger = int(np.ceil(self.lat * self.fps)) + 10
        if self.thread is None and len(self.queue) <= trigger:
            self.thread = threading.Thread(target=self._work, daemon=True,
                                           args=(state.copy(), {k: v.copy() for k, v in images.items()}, tick))
            self.thread.start()
        if self.queue:
            self.last = self.queue.popleft()
        return self.last, self.lat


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
            images = {c: (s[dataset_camera_key(s, c)] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy() for c in CAMERAS}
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
    runner.set_speed(args.num_steps, not args.no_bf16)
    # Joint-space safety box: what the robot visited in training, plus a margin.
    lo = runner.action_min[:6] - args.box_margin
    hi = runner.action_max[:6] + args.box_margin

    # Warm up CUDA kernels / tokenizer before touching the robot, so the first live tick is not slow.
    dummy = {c: np.zeros((480, 640, 3), np.uint8) for c in CAMERAS}
    for _ in range(2):
        runner(runner.state_min.copy(), dummy, args.task)
    runner.reset()

    # Optional hand-off: after the grasp is confirmed, continue with another checkpoint/task (e.g. grasp -> pour).
    then_runner = None
    if args.then_checkpoint:
        then_runner = PolicyRunner(Path(args.then_checkpoint), args.device, args.n_action_steps)
        then_runner.set_speed(args.num_steps, not args.no_bf16)
        for _ in range(2):
            then_runner(then_runner.state_min.copy(), dummy, args.then_task)
        then_runner.reset()
        log.info("hand-off ready: after a confirmed grasp, switch to %s with task '%s'", args.then_checkpoint, args.then_task)
    task, phase = args.task, "grasp"

    show = not args.no_show and bool(os.environ.get("DISPLAY"))
    if show:  # open the window now, before the arm is powered/moved: a display problem must not surface mid-run
        cv2.namedWindow("ur5e cameras", cv2.WINDOW_NORMAL)
        cv2.imshow("ur5e cameras", np.zeros((240, 1280, 3), np.uint8))
        cv2.waitKey(1)

    robot = UR5eFollower(UR5eFollowerConfig(
        ip=args.ip,
        use_gripper=not args.no_gripper,
        gripper_open_pos=args.gripper_open_pct / 100.0,
        control_hz=args.fps,
        max_relative_target=args.max_step,
        cameras={"side": camera_config(args.side, args.fps), "wrist": camera_config(args.wrist, args.fps)},
    ))

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    robot.connect()
    try:
        q = np.array(robot.get_joint_positions())
        log.info("current joints (rad): %s", np.round(q, 3).tolist())

        # Always start a run with the gripper open (it may still be closed from the last run).
        if not args.no_gripper and robot.get_gripper() > 0.05:
            if args.dry_run:
                log.info("gripper is closed (%.2f); a live run would open it first", robot.get_gripper())
            else:
                log.info("gripper is closed (%.2f): opening it before the run", robot.get_gripper())
                robot.set_gripper(0.0)
                t_open = time.perf_counter()
                while robot.get_gripper() > 0.05 and time.perf_counter() - t_open < 5.0:
                    time.sleep(0.05)
                log.info("gripper now %.2f", robot.get_gripper())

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
        n, overruns, clipped, max_lat, raw_grip, grip = 0, 0, 0, 0.0, 0.0, 0.0
        close_run = open_run = settled_run = gap_run = 0
        closed_at, cooldown_until, retries = 0, 0, 0
        pour_state, pour_t0, w3_start, pour_w3, hold_until, frozen = "-", 0, 0.0, 0.0, 0, None
        w3_hist: deque[float] = deque(maxlen=max(2, int(args.fps * args.pour_stall_sec)))
        gap_info = (-1, 0.0, 0.0, 9.9, 0)  # previous tick's image/arm features, written into the trace row
        q0 = np.array(robot.get_joint_positions(), dtype=np.float32)
        close_poses = np.array(json.loads((Path(args.checkpoint).parent / "close_poses.json").read_text())["poses"]) \
            if (Path(args.checkpoint).parent / "close_poses.json").exists() else None
        hist: deque[np.ndarray] = deque(maxlen=int(args.fps * args.auto_close_hold))
        keys = KeyPoll().__enter__()
        log.info("press 'c' at any time to close the gripper by hand")
        runs = Path(__file__).resolve().parent.parent / "runs"
        runs.mkdir(exist_ok=True)
        trace_name = time.strftime("run_%Y%m%d_%H%M%S")
        trace_file = open(runs / (trace_name + ".csv"), "w", newline="")
        frames_dir = runs / (trace_name + "_frames")
        trace = csv.writer(trace_file)
        trace.writerow(["tick", *[f"state_{m}" for m in MOTOR_NAMES], "raw_grip", "grip_cmd", *[f"act_{m}" for m in MOTOR_NAMES[:6]], "gap_x", "gap_area", "travel", "moved", "gap_run"])
        log.info("per-tick trace: %s", trace_file.name)
        chunks = AsyncChunks(runner, task, args.fps, args.blend)
        while not stop["flag"] and time.perf_counter() < t_end:
            t0 = time.perf_counter()
            obs = robot.get_observation()
            state = np.array([obs[f"{m}.pos"] for m in MOTOR_NAMES[: 6 if args.no_gripper else 7]], np.float32)
            if args.no_gripper:
                state = np.append(state, 0.0).astype(np.float32)
            action, lat = chunks.step(n, state, {c: obs[c] for c in CAMERAS})
            max_lat = max(max_lat, lat)
            raw_grip = max(raw_grip, float(action[6]))
            trace.writerow([n, *np.round(state, 4), round(float(action[6]), 3), grip, *np.round(action[:6], 4), *gap_info])

            joints = np.clip(action[:6], lo, hi)
            clipped += int(not np.allclose(joints, action[:6]))
            # Training data is binary and never re-opens after closing. A single noisy prediction used to
            # flip the gripper (and the policy then saw an "open" gripper again and restarted the grasp), so:
            # close only after `grip_close_ticks` consecutive high predictions, and once closed STAY closed
            # (there is no recovery behaviour, so never drop/spill). Re-opening only if --grip-release-sec > 0.
            raw = float(action[6])
            close_run = close_run + 1 if raw > args.grip_threshold else 0
            open_run = open_run + 1 if raw < 0.15 else 0
            # Assist: the policy often hovers at the grasp pose without ever committing to close (11 demos only).
            # Close when the arm has settled (barely moved over `auto_close_hold` s) within `auto_close_dist` rad
            # of a pose where a demo closed the gripper, or when 'c' is pressed.
            hist.append(state[:6].copy())
            dist = float(np.abs(close_poses - state[:6]).max(1).min()) if close_poses is not None else 9.9
            moved = float((np.max(hist, 0) - np.min(hist, 0)).max()) if len(hist) == hist.maxlen else 9.9
            settled_run = settled_run + 1 if (dist <= args.auto_close_dist and moved <= args.auto_close_settle) else 0
            in_gap, gap_x, gap_area = handle_in_gap(obs["wrist"], args.gap_x_min, args.gap_x_max, args.gap_min_area)
            travel = float(np.abs(state[:6] - q0).max())
            gap_run = gap_run + 1 if (in_gap and moved <= args.gap_settle and travel >= args.gap_min_travel) else 0
            gap_info = (gap_x, round(gap_area, 3), round(travel, 3), round(moved, 3), gap_run)
            if n % 15 == 0:  # snapshot for offline tuning of the close trigger
                frames_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(frames_dir / f"{n:05d}.jpg"), cv2.cvtColor(cv2.resize(obs["wrist"], (320, 240)), cv2.COLOR_RGB2BGR))
            if n < cooldown_until:  # just re-opened after a missed grasp: let the arm re-approach before closing again
                gap_run = close_run = 0
            if grip == 0.0 and not args.no_vision_close and gap_run >= int(args.gap_hold * args.fps):
                grip = 1.0
                log.warning("gripper CLOSED: handle between the fingers for %.1fs (body edge x=%d, area %.2f)", args.gap_hold, gap_x, gap_area)
            if keys.get().lower() == "c" and grip == 0.0:
                grip = 1.0
                log.warning("gripper CLOSED by keypress")
            if grip == 0.0 and args.auto_close and settled_run >= hist.maxlen:
                grip = 1.0
                log.warning("gripper CLOSED automatically: settled %.2fs at %.3f rad from a demo grasp pose", args.auto_close_hold, dist)
            if grip == 0.0 and close_run >= args.grip_close_ticks:
                grip = 1.0
            if grip == 1.0 and closed_at == 0:
                closed_at = n
            # Missed grasp: a gripper that closed on the handle stops at ~0.6; ~0.8+ means it closed on nothing.
            # Re-open and let the policy re-approach, then close again (vision/policy/key) after a cooldown.
            if (phase == "grasp" and grip == 1.0 and closed_at and n - closed_at >= int(args.regrasp_check_sec * args.fps)
                    and float(state[6]) >= args.empty_grip_threshold and not args.no_gripper):
                if retries < args.max_regrasp:
                    retries += 1
                    grip, closed_at, close_run, gap_run = 0.0, 0, 0, 0
                    cooldown_until = n + int(args.regrasp_wait * args.fps)
                    log.warning("gripper closed on NOTHING (measured %.2f >= %.2f): re-opening to retry the grasp (%d/%d)",
                                float(state[6]), args.empty_grip_threshold, retries, args.max_regrasp)
                else:
                    closed_at = n + 10**9
                    log.error("gripper closed on nothing again, but %d regrasp attempts are used up: leaving it closed", args.max_regrasp)
            elif grip == 1.0 and args.grip_release_sec > 0 and open_run >= int(args.grip_release_sec * args.fps):
                grip = 0.0
            if (then_runner is not None and phase == "grasp" and grip == 1.0 and closed_at and n - closed_at < 10**8
                    and n - closed_at >= int((args.regrasp_check_sec + args.handoff_sec) * args.fps)
                    and float(state[6]) < args.empty_grip_threshold):
                phase, runner, task = "pour", then_runner, args.then_task
                lo = runner.action_min[:6] - args.box_margin
                hi = runner.action_max[:6] + args.box_margin
                runner.reset()
                chunks = AsyncChunks(runner, task, args.fps, args.blend)
                pour_state, pour_t0, w3_start = ("watch" if args.pour_assist else "-"), n, float(state[5])
                w3_hist.clear()
                log.warning("HAND-OFF: grasp held (measured %.2f for %.1fs) -> now running '%s' on %s",
                            float(state[6]), args.handoff_sec, task, Path(args.then_checkpoint).parent.name)
            # Pour assist: the pour policy rolls wrist_3 only ~0.6 rad and then hovers, whereas the demos roll ~1.4-1.9 rad,
            # hold 4-8 s and come back. When wrist_3 has stalled partway, roll it on to --pour-w3-target, hold, and return it
            # to the angle it had when the pitcher was picked up (upright), then hold still.
            if pour_state != "-":
                w3_hist.append(float(state[5]))
                step = args.pour_rate / args.fps
                if pour_state == "watch":
                    if (n - pour_t0 >= args.pour_min_sec * args.fps and len(w3_hist) == w3_hist.maxlen
                            and max(w3_hist) - min(w3_hist) <= args.pour_stall_range
                            and w3_start - float(state[5]) >= args.pour_min_roll):
                        pour_state, pour_w3 = "deepen", float(state[5])
                        log.warning("POUR ASSIST: wrist_3 stalled at %.2f (started %.2f): rolling on to %.2f", pour_w3, w3_start, args.pour_w3_target)
                elif pour_state == "deepen":
                    pour_w3 = max(pour_w3 - step, args.pour_w3_target)
                    if pour_w3 <= args.pour_w3_target:
                        pour_state, hold_until = "hold", n + int(args.pour_hold * args.fps)
                        log.warning("POUR ASSIST: at %.2f, holding %.1fs", pour_w3, args.pour_hold)
                elif pour_state == "hold":
                    if n >= hold_until:
                        pour_state = "return"
                        log.warning("POUR ASSIST: returning wrist_3 to %.2f", w3_start)
                elif pour_state == "return":
                    pour_w3 = min(pour_w3 + step, w3_start)
                    if pour_w3 >= w3_start:
                        pour_state = "done"
                        frozen = joints.copy()
                        frozen[5] = w3_start
                        log.warning("POUR ASSIST: done, holding the pitcher upright")
                if pour_state in ("deepen", "hold", "return"):
                    joints[5] = np.clip(pour_w3, lo[5], hi[5])
                elif pour_state == "done":
                    joints = frozen.copy()
            if show and n % 2 == 0:
                view = np.hstack([cv2.cvtColor(obs[c], cv2.COLOR_RGB2BGR) for c in CAMERAS])
                txt = (f"{phase.upper()}  t={n * period:5.1f}s  grip={'CLOSED' if grip else 'open'} (meas {state[6]:.2f})  "
                       f"pour={pour_state}  handle-in-gap={in_gap}")
                cv2.rectangle(view, (0, 0), (view.shape[1], 30), (0, 0, 0), -1)
                cv2.putText(view, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                for i, c in enumerate(CAMERAS):
                    cv2.putText(view, c, (8 + i * obs[c].shape[1], view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("ur5e cameras", view)
                cv2.waitKey(1)
            cmd = {f"{m}.pos": float(v) for m, v in zip(MOTOR_NAMES, [*joints, grip])}

            if not args.dry_run:
                robot.send_action(cmd)
            if n % args.fps == 0 or args.dry_run and n % 5 == 0:
                log.info("t=%5.1fs  q=%s  target=%s  grip=%.0f (raw %.2f, max %.2f, measured %.2f) moved %.3f  travel %.2f gap=%s(x=%d, a=%.2f, %d) pour=%s  chunk=%3.0fms", n * period,
                         np.round(state[:6], 3).tolist(), np.round(joints, 3).tolist(), grip, raw, raw_grip, state[6], moved, travel, in_gap, gap_x, gap_area, gap_run, pour_state, lat * 1000)
                raw_grip = 0.0

            n += 1
            spare = period - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)
            else:
                overruns += 1
        trace_file.close()
        keys.__exit__()
        if show:
            cv2.destroyAllWindows()
        log.info("stopped after %d ticks (%.1fs): %d overran %.0f ms, %d clipped to the safety box, "
                 "worst inference %.0f ms", n, n * period, overruns, period * 1000, clipped, max_lat * 1000)
    finally:
        try:
            robot.stop()
        finally:
            robot.disconnect()


def handle_in_gap(img: np.ndarray, lo_x: int, hi_x: int, min_area: float) -> tuple[bool, int, float]:
    """Wrist-camera check that the pitcher is where the demos closed the gripper (handle between the fingers).

    The bean-filled body is segmented by colour (the clear handle can't be); at the demos' close moment its right
    edge was at x=275..333 of 640 (the handle bar then sits between the fingers) and it filled 10-14% of the frame.
    Returns (in_gap, right_edge_x_in_640_units, body_area_fraction). `img` is RGB."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 110)).astype(np.uint8)
    m[: int(h * 100 / 480)] = 0
    cols = m[int(h * 100 / 480): int(h * 420 / 480)].sum(0)
    xs = np.flatnonzero(cols >= 15 * h / 480)
    edge = int(xs.max() * 640 / w) if len(xs) else -1
    area = float(m.mean())
    return (lo_x <= edge <= hi_x and area >= min_area), edge, area


class KeyPoll:
    """Non-blocking single-key reads from the terminal (cbreak), restored on exit. No-op without a tty."""

    def __enter__(self):
        self.ok = sys.stdin.isatty()
        if self.ok:
            self.old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def get(self) -> str:
        if self.ok and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return ""

    def __exit__(self, *exc):
        if self.ok:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)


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
    rob.add_argument("--side", "--external", "--overhead", dest="side", required=True,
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
    rob.add_argument("--grip-threshold", type=float, default=0.4,
                     help="predicted gripper value above which the gripper closes (reopens 0.15 below it)")
    rob.add_argument("--grip-close-ticks", type=int, default=3, help="consecutive ticks above the threshold before closing")
    rob.add_argument("--grip-release-sec", type=float, default=0.0,
                     help="0 (default) = once closed, never re-open during the run; >0 = re-open after the prediction stays near 0 that long")
    rob.add_argument("--num-steps", type=int, default=3, help="flow-matching denoising steps (training default 10; fewer = faster)")
    rob.add_argument("--no-bf16", action="store_true", help="disable bf16 autocast")
    rob.add_argument("--empty-grip-threshold", type=float, default=0.80, help="measured gripper (0 open..1 closed) at/above this after closing = closed on nothing")
    rob.add_argument("--regrasp-check-sec", type=float, default=1.0, help="seconds after closing before checking whether it grasped something")
    rob.add_argument("--regrasp-wait", type=float, default=3.0, help="seconds after a re-open before another close is allowed")
    rob.add_argument("--max-regrasp", type=int, default=5, help="max re-open/retry attempts per run")
    rob.add_argument("--then-checkpoint", default=None, help="checkpoint to switch to once the grasp is confirmed (e.g. the grasp+pour model)")
    rob.add_argument("--then-task", default="pour water from the clear pitcher into the cup", help="task text for --then-checkpoint")
    rob.add_argument("--handoff-sec", type=float, default=2.0, help="seconds the grasp must stay held (not empty) before switching")
    rob.add_argument("--no-pour-assist", dest="pour_assist", action="store_false", help="disable the wrist_3 pour assist after the hand-off")
    rob.add_argument("--pour-w3-target", type=float, default=-4.6, help="wrist_3 angle (rad) to roll to when pouring (demos: -4.3..-4.7)")
    rob.add_argument("--pour-rate", type=float, default=0.25, help="wrist_3 roll speed (rad/s) while the assist is active")
    rob.add_argument("--pour-hold", type=float, default=5.0, help="seconds to hold the pour angle (demos: 4-8 s)")
    rob.add_argument("--pour-min-sec", type=float, default=5.0, help="seconds after the hand-off before the stall check can start")
    rob.add_argument("--pour-stall-sec", type=float, default=3.0, help="wrist_3 must change less than --pour-stall-range over this long to count as stalled")
    rob.add_argument("--pour-stall-range", type=float, default=0.10, help="rad")
    rob.add_argument("--pour-min-roll", type=float, default=0.3, help="rad wrist_3 must already have rolled from the grasp angle before the assist may start")
    rob.add_argument("--no-show", action="store_true", help="do not open the live camera window")
    rob.add_argument("--no-vision-close", action="store_true", help="disable closing when the handle is seen between the fingers")
    rob.add_argument("--gap-x-min", type=int, default=255, help="wrist image (640 wide): min x of the pitcher body's right edge")
    rob.add_argument("--gap-x-max", type=int, default=335, help="wrist image (640 wide): max x of the pitcher body's right edge")
    rob.add_argument("--gap-min-area", type=float, default=0.11, help="min fraction of the wrist image covered by the pitcher body")
    rob.add_argument("--gap-min-travel", type=float, default=0.58, help="rad (max joint) the arm must have moved from its start pose before a vision close is allowed")
    rob.add_argument("--gap-hold", type=float, default=0.5, help="seconds the handle must stay in the gap (arm settled) before closing")
    rob.add_argument("--gap-settle", type=float, default=0.06, help="max joint movement (rad) over the auto-close hold window to count as settled")
    rob.add_argument("--auto-close-dist", type=float, default=0.10, help="rad (max joint) from a demo grasp pose to allow auto-close")
    rob.add_argument("--auto-close-settle", type=float, default=0.03, help="max joint movement (rad) over the hold time to count as settled")
    rob.add_argument("--auto-close-hold", type=float, default=1.0, help="seconds the arm must stay settled before auto-closing")
    rob.add_argument("--auto-close", action="store_true",
                     help="EXPERIMENTAL, off by default: close when settled near a demo grasp pose. Joint-space proximity "
                          "to past demos cannot see where today's pitcher is (it closed ~3 in early); use 'c' instead")
    rob.add_argument("--blend", type=int, default=10, help="steps to cross-fade between consecutive chunks")
    rob.add_argument("--no-gripper", action="store_true")
    rob.add_argument("--dry-run", action="store_true", help="run inference on live data, never command the arm")
    rob.add_argument("--force", action="store_true", help="allow a start pose outside the training range")

    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S", force=True)
    run_offline(args) if args.mode == "offline" else run_robot(args)


if __name__ == "__main__":
    sys.exit(main())
