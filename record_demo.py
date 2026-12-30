"""
LeRobotDataset recording of UR5e demonstrations. Used by teleop_main.py; also a self-test.

Each recorded frame holds what the UR5e did at one control step:
  observation.state                 6 joint angles (rad) [+ gripper if enabled]   <- UR5e, measured
  observation.images.side/wrist/front RGB camera frames                          <- cameras
  action                            the joint targets commanded to the UR5e (from the UR3e leader)
  task                              text description of the demonstration

Frames are only added while the UR5e is actually following the leader, so `action` is always a command
that was really sent to the arm.

Self-test (no robot needed, writes a throwaway dataset and reads it back):
    python record_demo.py --selftest
"""

import argparse
import shutil
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np

from lerobot.datasets import LeRobotDataset
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features


IDLE_THRESH = 0.02  # rad (or gripper units): the leader counts as moving once any value is this far from its first value
PREROLL_SEC = 0.3  # kept before that moment so the episode starts at rest, just before the motion


def motion_start(actions: np.ndarray, fps: int = 30, thresh: float = IDLE_THRESH, preroll_sec: float = PREROLL_SEC) -> int:
    """Index of the first frame to keep in a recorded episode: the leader's first move (any action value more than `thresh`
    from the first action) minus a short pre-roll. 0 if it never moves. Same rule as DemoRecorder's live trimming."""
    dev = np.abs(np.asarray(actions, dtype=float) - np.asarray(actions, dtype=float)[0]).max(axis=1)
    moved = np.flatnonzero(dev > thresh)
    return max(0, int(moved[0]) - int(round(preroll_sec * fps))) if len(moved) else 0


class StaleFrameGuard:
    """Spots a camera whose image has stopped changing (frozen stream, USB drop). A live sensor never returns two
    bit-identical 640x480 frames in a row, so `max_repeat_s` of identical frames means the camera is stalled."""

    def __init__(self, fps: int = 30, max_repeat_s: float = 0.5):
        self.limit = max(2, int(round(max_repeat_s * fps)))
        self._prev: dict[str, np.ndarray] = {}
        self.runs: dict[str, int] = {}

    def update(self, obs: dict) -> list[str]:
        """Feed one observation; returns the cameras that have been repeating for at least `max_repeat_s`."""
        stalled = []
        for name, img in obs.items():
            if not (isinstance(img, np.ndarray) and img.ndim == 3):
                continue
            prev = self._prev.get(name)
            same = prev is not None and prev.shape == img.shape and np.array_equal(prev, img)
            self.runs[name] = self.runs.get(name, 0) + 1 if same else 0
            self._prev[name] = img
            if self.runs[name] >= self.limit:
                stalled.append(name)
        return stalled


class DemoRecorder:
    """Records UR5e demonstrations into a LeRobotDataset. The dataset is created on the first `start()`."""

    def __init__(self, robot, root: Path, fps: int = 30, task: str = "teleoperation demo", use_videos: bool = True,
                 repo_id: str = "local/ur5e_demo", trim_idle: bool = True, idle_thresh: float = IDLE_THRESH,
                 preroll_sec: float = PREROLL_SEC):
        self.robot = robot  # only its observation_features / action_features / robot_type are used
        self.root = Path(root)
        self.fps = fps
        self.task = task
        self.use_videos = use_videos
        self.repo_id = repo_id
        self.dataset: LeRobotDataset | None = None
        self.recording = False
        self.frames = 0  # frames in the current episode
        self.episodes = 0  # saved episodes
        self.trim_idle, self.idle_thresh = trim_idle, idle_thresh
        self._preroll: deque = deque(maxlen=max(1, int(round(preroll_sec * fps))))  # (obs, action) while the leader is still
        self._first_action: np.ndarray | None = None
        self._moved = False
        self.trimmed = 0  # idle frames dropped from the start of the current episode
        self.guard = StaleFrameGuard(fps)
        self.stalled: list[str] = []  # cameras that are repeating frames right now
        self.stall_ticks: dict[str, int] = {}  # per camera, ticks spent stalled in the current episode

    # ── dataset ──────────────────────────────────────────────────────────────
    def _create_dataset(self) -> LeRobotDataset:
        features = combine_feature_dicts(
            hw_to_dataset_features(self.robot.action_features, "action", use_video=self.use_videos),
            hw_to_dataset_features(self.robot.observation_features, "observation", use_video=self.use_videos),
        )
        num_cameras = sum(1 for v in self.robot.observation_features.values() if isinstance(v, tuple))
        if (self.root / "meta" / "info.json").exists():
            # Collecting many demonstrations of one task over several sessions: append to the dataset.
            ds = LeRobotDataset.resume(self.repo_id, root=self.root, image_writer_threads=4 * num_cameras)
            old = {k: v["shape"] for k, v in ds.features.items() if k.startswith(("observation", "action"))}
            new = {k: v["shape"] for k, v in features.items()}
            if old != new:
                raise RuntimeError(
                    f"Cannot append to {self.root}: its features {old} differ from this session's {new} "
                    "(e.g. recorded with --no-gripper, or different cameras). Use another --dataset-name."
                )
            self.episodes = ds.meta.total_episodes
            print(f"[REC] Appending to existing dataset with {self.episodes} episode(s)")
            return ds
        return LeRobotDataset.create(
            self.repo_id,
            self.fps,
            root=self.root,
            robot_type=getattr(self.robot, "robot_type", "ur5e_follower"),
            features=features,
            use_videos=self.use_videos,
            image_writer_threads=4 * num_cameras,
        )

    # ── episode control ──────────────────────────────────────────────────────
    def start(self) -> None:
        if self.recording:
            return
        if self.dataset is None:
            self.dataset = self._create_dataset()
            print(f"[REC] Dataset: {self.root}")
        self.recording = True
        self.frames = 0
        self._preroll.clear()
        self._first_action, self._moved, self.trimmed = None, False, 0
        self.stall_ticks = {}
        print(f"[REC] Episode {self.episodes} started")

    def check_cameras(self, obs: dict) -> list[str]:
        """Call once per control cycle (recording or not): returns the cameras that are repeating frames, and counts
        the stalled ticks of the episode being recorded."""
        self.stalled = self.guard.update(obs)
        if self.recording:
            for name in self.stalled:
                self.stall_ticks[name] = self.stall_ticks.get(name, 0) + 1
        return self.stalled

    def add_frame(self, obs: dict, action: dict) -> None:
        """Add one {observation, action} step. `obs`/`action` use the UR5eFollower key names."""
        if not self.recording:
            return
        if self.trim_idle and not self._moved:
            # The leader has not moved yet: keep only the last few frames (pre-roll) until it does, so that every
            # episode starts just before the motion instead of with seconds of a still arm (a policy trained on those
            # learns to sit still at the start pose).
            vec = np.array([v for k, v in sorted(action.items()) if k.endswith(".pos")], dtype=float)
            if self._first_action is None:
                self._first_action = vec
            if np.abs(vec - self._first_action).max() <= self.idle_thresh:
                if len(self._preroll) == self._preroll.maxlen:
                    self.trimmed += 1
                self._preroll.append((obs, action))
                return
            self._moved = True
            for o, a in self._preroll:
                self._commit(o, a)
            self._preroll.clear()
            if self.trimmed:
                print(f"\n[REC] trimmed {self.trimmed} idle frames ({self.trimmed / self.fps:.1f}s) from the start")
        self._commit(obs, action)

    def _commit(self, obs: dict, action: dict) -> None:
        features = self.dataset.features
        frame = {
            **build_dataset_frame(features, obs, prefix="observation"),
            **build_dataset_frame(features, action, prefix="action"),
            "task": self.task,
        }
        self.dataset.add_frame(frame)
        self.frames += 1

    def save(self) -> bool:
        """Stop recording and write the episode (encodes video, can take several seconds)."""
        if not self.recording:
            print("[SAVE] Not recording")
            return False
        self.recording = False
        if self.frames == 0:
            print("[SAVE] Nothing recorded (the UR5e must be following, and the leader must move). Episode discarded.")
            self._preroll.clear()
            self.dataset.clear_episode_buffer()
            return False
        n = self.frames
        for name, ticks in self.stall_ticks.items():
            print(f"\n[WARN] camera '{name}' repeated the same frame for {ticks / self.fps:.1f}s of this episode "
                  "(stalled stream). Consider discarding it (D) next time.")
        print(f"\n[SAVE] Saving episode {self.episodes} ({n} frames, {n / self.fps:.1f}s)...")
        t0 = time.time()
        self.dataset.save_episode()
        self.episodes += 1
        print(f"[SAVED] Episode {self.episodes - 1} in {time.time() - t0:.1f}s")
        return True

    def discard(self) -> None:
        if not self.recording:
            print("[DISCARD] Not recording")
            return
        self.recording = False
        n, self.frames = self.frames, 0
        self.dataset.clear_episode_buffer()
        print(f"[DISCARDED] Episode ({n} frames)")

    def finalize(self) -> None:
        """Flush and close the dataset. Must be called once at the end or the dataset is invalid."""
        if self.recording:
            print(f"[REC] Unsaved episode with {self.frames} frames discarded (press S to save before quitting)")
            self.recording = False
            self.dataset.clear_episode_buffer()
        if self.dataset is not None:
            self.dataset.finalize()
            print(f"[REC] Dataset closed: {self.episodes} episode(s) in total in {self.root}")


# ── self-test ────────────────────────────────────────────────────────────────
def selftest() -> int:
    """Record synthetic frames shaped like the real UR5e + two cameras, then read the dataset back."""
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.ur5e_follower import JOINT_NAMES, UR5eFollower, UR5eFollowerConfig

    cams = {n: OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30) for n in ("side", "wrist", "front")}
    robot = UR5eFollower(UR5eFollowerConfig(id="selftest", use_gripper=True, cameras=cams))  # not connected
    tmp = Path(tempfile.mkdtemp(prefix="ur5e_record_selftest_"))
    root = tmp / "dataset"
    n_frames, n_episodes = 45, 2
    ok = True
    try:
        rec = DemoRecorder(robot, root, fps=30, task="selftest")
        rng = np.random.default_rng(0)
        for ep in range(n_episodes):
            rec.start()
            for i in range(n_frames):
                q = np.array([0.5, -1.5, 1.2, -1.3, 4.7, 0.0]) + 0.01 * i
                obs = {f"{n}.pos": float(v) for n, v in zip(JOINT_NAMES, q)}
                obs["gripper.pos"] = float(ep)  # 0 open / 1 closed
                for cam in ("side", "wrist", "front"):
                    obs[cam] = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
                action = {f"{n}.pos": float(v) + 0.02 for n, v in zip(JOINT_NAMES, q)}
                action["gripper.pos"] = float(ep)
                rec.add_frame(obs, action)
            rec.save()
        rec.finalize()

        # a second session appends to the same dataset
        rec2 = DemoRecorder(robot, root, fps=30, task="selftest")
        rec2.start()
        for i in range(n_frames):
            q = np.array([0.5, -1.5, 1.2, -1.3, 4.7, 0.0]) + 0.01 * i
            obs = {f"{n}.pos": float(v) for n, v in zip(JOINT_NAMES, q)}
            obs["gripper.pos"] = 1.0
            for cam in ("side", "wrist", "front"):
                obs[cam] = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
            rec2.add_frame(obs, {**{f"{n}.pos": float(v) + 0.02 for n, v in zip(JOINT_NAMES, q)}, "gripper.pos": 1.0})
        rec2.save()
        rec2.finalize()
        n_episodes += 1

        # idle-start trimming: 60 still frames, then a jump; only the last 9 (0.3 s) still frames are kept
        rec3 = DemoRecorder(robot, tmp / "trim", fps=30, task="selftest", repo_id="local/ur5e_trim_selftest")
        rec3.start()
        idle_q = np.array([0.5, -1.5, 1.2, -1.3, 4.7, 0.0])
        actions_all = []
        for i in range(100):
            q = idle_q + (0.05 + 0.01 * (i - 60) if i >= 60 else 0.0)
            obs = {f"{n}.pos": float(v) for n, v in zip(JOINT_NAMES, idle_q)}
            obs["gripper.pos"] = 0.0
            for cam in ("side", "wrist", "front"):
                obs[cam] = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
            act = {f"{n}.pos": float(v) for n, v in zip(JOINT_NAMES, q)}
            act["gripper.pos"] = 0.0
            actions_all.append([act[f"{n}.pos"] for n in JOINT_NAMES] + [0.0])
            rec3.add_frame(obs, act)
        n_kept, n_trimmed = rec3.frames, rec3.trimmed
        rec3.save()
        rec3.finalize()
        ds3 = LeRobotDataset("local/ur5e_trim_selftest", root=tmp / "trim")
        first_a = ds3[0]["action"].numpy()
        trim_ok = (n_kept == 49 and n_trimmed == 51 and ds3.num_frames == 49 and abs(first_a[0] - 0.5) < 1e-4
                   and motion_start(np.array(actions_all)) == 51)

        # stalled-camera guard: a camera that repeats one frame is flagged after 0.5 s, a live one never is
        guard = StaleFrameGuard(fps=30, max_repeat_s=0.5)
        live = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        frozen = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        flagged = []
        for i in range(40):
            live = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
            flagged.append(guard.update({"side": live, "wrist": frozen, "q.pos": 0.0}))
        stale_ok = flagged[5] == [] and flagged[-1] == ["wrist"] and all("side" not in f for f in flagged)

        ds = LeRobotDataset("local/ur5e_demo", root=root)
        print(f"\nRead back: {ds.num_episodes} episodes, {ds.num_frames} frames, fps={ds.fps}")
        print("features:", {k: v["shape"] for k, v in ds.features.items() if k.startswith(("observation", "action"))})
        item = ds[0]
        for k in ("observation.state", "action", "observation.images.side", "observation.images.wrist", "observation.images.front"):
            print(f"  {k}: shape={tuple(item[k].shape)} dtype={item[k].dtype}")
        checks = {
            "3 episodes (2 + 1 appended)": ds.num_episodes == n_episodes,
            "frame count": ds.num_frames == n_frames * n_episodes,
            "state has 7 values (6 joints + gripper)": tuple(item["observation.state"].shape) == (7,),
            "action has 7 values (6 joints + gripper)": tuple(item["action"].shape) == (7,),
            "side image": tuple(item["observation.images.side"].shape) == (3, 480, 640),
            "wrist image": tuple(item["observation.images.wrist"].shape) == (3, 480, 640),
            "front image": tuple(item["observation.images.front"].shape) == (3, 480, 640),
            "stalled camera detected": stale_ok,
            "idle start trimmed to 0.3 s before the first move (100 -> 49 frames)": trim_ok,
            "action recorded": abs(float(item["action"][0]) - 0.52) < 1e-4,
            "gripper in last episode": abs(float(ds[ds.num_frames - 1]["action"][6]) - 1.0) < 1e-4,
        }
        for name, passed in checks.items():
            print(f"  [{'OK' if passed else 'FAIL'}] {name}")
        ok = all(checks.values())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LeRobotDataset demo recorder")
    parser.add_argument("--selftest", action="store_true", help="record synthetic data and read it back")
    args = parser.parse_args()
    if not args.selftest:
        parser.error("this module is used by teleop_main.py; run with --selftest to test it")
    sys.exit(selftest())
