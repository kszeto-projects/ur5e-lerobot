"""
Main teleoperation script: UR3e leader (hand-guided freedrive) -> UR5e follower, with cameras.

Built on the LeRobot classes (UR3eLeader / UR5eFollower). Start new work (recording, policies, ...) in
`on_step()` below. Demonstrations are recorded into a LeRobotDataset by record_demo.py.

Controls:
  SPACE   - toggle UR3e freedrive. When turning it ON you are asked whether the UR5e should follow:
              y = UR5e slowly moves to match the UR3e pose (if needed), then freedrive + follow start
              n = freedrive only, UR5e does not move
              any other key = cancel
  E       - toggle FOLLOW on/off while the UR3e is in freedrive (same prompt / slow match move)
  R       - start recording an episode (only while the UR5e is following the UR3e). The still start is trimmed
            automatically: frames are kept from 0.3 s before the leader first moves (--no-trim-idle to keep them)
  C       - while recording: cut here and continue with the next task (--next-task "text", repeatable). Each part
            is saved as its own episode with its own task text; extra C presses after the last text are ignored
  S       - stop and SAVE the episode to the dataset (video encoding can take a few seconds)
  D       - discard the current episode (all its parts, if it was cut)
  G       - toggle the UR5e gripper from the keyboard (same as a pedal press)
  V       - toggle the live camera window
  Q       - quit (freedrive and following are always stopped on exit)

FOOT PEDAL (on by default, --no-gripper turns it off): the pedal wired to UR3e input CI4 controls the UR5e Robotiq gripper.
  --pedal-mode toggle (default): each press closes the gripper, the next press opens it
  --pedal-mode hold:             closed while the pedal is pressed, open when released
"Open" opens the gripper only to --gripper-open-pct (default 40%) of its full opening; "close" closes all the way.
Keep the pedal released while the script starts (that level is taken as "released"). The gripper works
whether or not the UR5e is following, and its command is part of the recorded action.

SAFETY: the UR5e moves while FOLLOW is on. Keep both e-stops in reach and the workspace clear.
UR5e joint steps are clipped to --max-step rad per cycle.

Usage:
  python teleop_main.py [--no-cameras] [--no-display] [--no-gripper] [--gripper-open-pct 40] [--hz 30] [--max-step 0.08] [--lookahead 0.05] [--gain 600]
                        [--pedal-input CI4] [--pedal-mode toggle|hold] [--pedal-debounce-ms 80]
                        [--task "grasp the clear pitcher"] [--next-task "..."] [--dataset-name ur5e_grasp_pitcher] [--dataset-root datasets] [--no-video]

Recorded data goes to <dataset-root>/<dataset-name> (default datasets/ur5e_grasp_pitcher, task "grasp the clear pitcher").
Episodes from later sessions are appended to the same dataset, so keep the same name to collect one task over several sessions.

Requires Remote Control enabled on both pendants and no program running.
Close any other camera viewer (test_camera_stream.py) first: only one process can open a camera.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # robotiq_gripper, teleop_freedrive.Keyboard

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.ur5e_follower import JOINT_NAMES, UR5eFollower, UR5eFollowerConfig
from lerobot.teleoperators.ur3e_leader import UR3eLeader, UR3eLeaderConfig
from camera_paths import camera_paths
from pedal import DebouncedPedal, bit_name, gripper_target, parse_input
from record_demo import DemoRecorder
from teleop_freedrive import Keyboard

ALIGN_TOLERANCE = 0.05  # rad; below this the arms count as already aligned


# The wrist camera uses compressed video (MJPG): uncompressed streams from several cameras on one USB 2.0 bus
# saturate it and the wrist camera used to stall after a few seconds.
CAMERA_FOURCC = {"wrist": "MJPG"}


def on_step(obs: dict, action: dict, following: bool, recorder: DemoRecorder) -> None:
    """Called once per control cycle with the follower's observation and the action (UR5e joint targets,
    gripper 0-1) taken from the leader. `obs` holds '<joint>.pos' floats plus 'side' / 'wrist' (and 'front' if connected)
    (H, W, 3) uint8 RGB images. `action` is the clipped command actually sent while following.

    Records the frame while an episode is being recorded and the UR5e is following (so `action` is a
    command that was really sent). Add other per-step work (e.g. running a policy) here.
    """
    recorder.check_cameras(obs)  # notes cameras that stop updating (shown in the status line, warned on save)
    if recorder.recording and following:
        recorder.add_frame(obs, action)


WINDOW = "cameras (V to hide)"
_window_ready = False


def show_cameras(obs: dict, camera_names: list[str]) -> None:
    """Show the cameras stacked vertically (one small window, 480x360 per camera)."""
    global _window_ready
    frames = []
    for name in camera_names:
        img = cv2.cvtColor(obs[name], cv2.COLOR_RGB2BGR)  # LeRobot cameras return RGB; OpenCV shows BGR
        img = cv2.resize(img, (480, 360))
        cv2.putText(img, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        frames.append(img)
    if frames and not _window_ready:
        # 480 wide, 360 high per camera. The desktop may open it behind the editor / terminal: find it with
        # Alt+Tab / the Activities overview ("cameras (V to hide)").
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 480, 360 * len(frames))
        _window_ready = True
    if frames:
        cv2.imshow(WINDOW, np.vstack(frames))
    cv2.waitKey(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="UR3e leader -> UR5e follower teleoperation")
    parser.add_argument("--leader-ip", default="192.168.0.111", help="UR3e (leader) IP")
    parser.add_argument("--follower-ip", default="192.168.0.99", help="UR5e (follower) IP")
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--max-step", type=float, default=0.08, help="max UR5e joint step per cycle (rad)")
    parser.add_argument("--lookahead", type=float, default=0.05, metavar="S",
                        help="servoJ lookahead time, 0.03-0.2 s: smaller = tighter tracking, less smoothing")
    parser.add_argument("--gain", type=float, default=600.0, help="servoJ gain, 100-2000: larger = tighter tracking")
    parser.add_argument("--no-cameras", action="store_true", help="don't open the cameras")
    parser.add_argument("--no-display", action="store_true", help="open the cameras but start with no window")
    parser.add_argument("--no-gripper", action="store_true",
                        help="run without the Robotiq gripper and foot pedal (they are on by default)")
    parser.add_argument("--gripper-open-pct", type=float, default=40.0, metavar="PCT",
                        help="how far an 'open' command opens the gripper, as a percentage of its full opening "
                             "(default 40; 100 = fully open). Closing is always all the way")
    parser.add_argument("--gripper", action="store_true", help=argparse.SUPPRESS)  # old flag, now the default
    parser.add_argument("--pedal-input", type=parse_input, default=parse_input("CI4"), help="UR3e input of the pedal")
    parser.add_argument("--pedal-mode", choices=["toggle", "hold"], default="toggle")
    parser.add_argument("--pedal-debounce-ms", type=float, default=80.0)
    parser.add_argument("--task", default="grasp the clear pitcher", help="task description stored with every frame")
    parser.add_argument("--next-task", action="append", default=[], metavar="TEXT",
                        help="task text of the NEXT part of a recording; repeat it for more parts. While recording, C ends "
                             "the current part and continues with the next text, and each part is saved as its own episode. "
                             "C after the last text is ignored")
    parser.add_argument("--dataset-name", default="ur5e_grasp_pitcher",
                        help="dataset folder; if it already exists new episodes are appended to it")
    parser.add_argument("--dataset-root", default="datasets", help="folder that holds the recorded datasets")
    parser.add_argument("--no-video", action="store_true", help="store camera frames as images instead of MP4 video")
    parser.add_argument("--no-trim-idle", action="store_true",
                        help="record from the moment R is pressed. By default the still start of an episode is dropped: "
                             "recording begins --preroll-sec before the leader first moves")
    parser.add_argument("--idle-thresh", type=float, default=0.02, metavar="RAD",
                        help="the leader counts as moving once any joint (or the gripper) is this far from its first value")
    parser.add_argument("--preroll-sec", type=float, default=0.3, help="seconds of stillness kept before the first move")
    args = parser.parse_args()
    if not 5.0 <= args.gripper_open_pct <= 100.0:
        parser.error("--gripper-open-pct must be between 5 and 100")
    args.gripper = not args.no_gripper

    cameras = {}
    if not args.no_cameras:
        cameras = {
            name: OpenCVCameraConfig(
                index_or_path=Path(path), width=640, height=480, fps=30, fourcc=CAMERA_FOURCC.get(name)
            )
            for name, path in camera_paths().items()
        }

    leader = UR3eLeader(UR3eLeaderConfig(id="ur3e_leader", ip=args.leader_ip))
    follower = UR5eFollower(
        UR5eFollowerConfig(
            id="ur5e_follower",
            ip=args.follower_ip,
            use_gripper=args.gripper,
            gripper_open_pos=1.0 - args.gripper_open_pct / 100.0,  # fraction of travel toward closed
            control_hz=args.hz,
            max_relative_target=args.max_step,
            servo_lookahead_time=args.lookahead,
            servo_gain=args.gain,
            cameras=cameras,
        )
    )

    print("Connecting to leader (UR3e) and follower (UR5e)...")
    leader.connect()
    try:
        follower.connect()
    except Exception:
        leader.disconnect()
        raise
    print("Connected.\n")
    pedal = None
    grip_cmd = 0.0  # 0 = open, 1 = closed
    if args.gripper:
        grip_cmd = 1.0 if follower.get_gripper() > 0.5 else 0.0
        leader.set_gripper(grip_cmd)  # the recorded action starts from the real gripper state
        pedal = DebouncedPedal(leader.get_digital_input_bits, args.pedal_input, args.pedal_debounce_ms / 1000)
        print(f"Gripper on. Pedal {bit_name(args.pedal_input)} ({args.pedal_mode} mode, released level = {pedal.idle}); "
              f"gripper is {'closed' if grip_cmd else 'open'}.\n")
    recorder = DemoRecorder(
        follower,
        root=Path(args.dataset_root) / args.dataset_name,
        fps=int(args.hz),
        task=args.task,
        tasks=[args.task, *args.next_task],
        use_videos=not args.no_video,
        repo_id=f"local/{args.dataset_name}",
        trim_idle=not args.no_trim_idle,
        idle_thresh=args.idle_thresh,
        preroll_sec=args.preroll_sec,
    )
    print(__doc__)
    print("─" * 50)

    dt = 1.0 / args.hz
    camera_names = list(cameras)
    display = bool(camera_names) and not args.no_display
    following = False
    pending = None  # None | 'freedrive' | 'follow': waiting for a y/n answer

    def match_and_follow() -> bool:
        """Slowly move the UR5e onto the UR3e pose if needed, then start following. True on success."""
        nonlocal following
        follower_q = follower.get_joint_positions()
        leader.align_to(follower_q)
        target = [leader.get_action()[f"{n}.pos"] for n in JOINT_NAMES]
        diff = max(abs(t - q) for t, q in zip(target, follower_q))
        if diff > ALIGN_TOLERANCE:
            print(f"\n[FOLLOW] UR5e is {diff:.2f} rad from the UR3e pose; moving it slowly to match...")
            if not follower.move_to(target, speed=0.2, acceleration=0.3):
                print("[FOLLOW] UR5e move failed (protective stop, limits or unreachable pose). Not following.")
                return False
        following = True
        print("[FOLLOW ON]  UR5e is following the UR3e")
        return True

    def set_freedrive(on: bool) -> None:
        leader.set_freedrive(on)
        print("[FREEDRIVE ON]  Guide the UR3e freely" if on else "[FREEDRIVE OFF] UR3e holding position")

    def set_gripper(target: float, source: str) -> None:
        nonlocal grip_cmd
        grip_cmd = follower.set_gripper(target)
        leader.set_gripper(grip_cmd)  # recorded action
        print(f"\n[GRIPPER] {'CLOSE' if grip_cmd > 0.5 else 'OPEN'} ({source})")

    def stop_following() -> None:
        nonlocal following
        if following:
            follower.stop()
            following = False
            print("\n[FOLLOW OFF] UR5e stopped")

    try:
        with Keyboard() as kb:
            while True:
                t_start = time.time()
                key = kb.get_key()

                # ── answer to "should the UR5e follow?" ────────────────────
                if pending and key is not None:
                    answered, pending = pending, None
                    if key == "y":
                        # The UR3e is still holding position here, so the UR5e can safely match it first.
                        if match_and_follow() and answered == "freedrive":
                            set_freedrive(True)
                        elif answered == "freedrive":
                            print("[FREEDRIVE] Not enabled (UR5e could not match). Press SPACE to retry.")
                    elif key == "n" and answered == "freedrive":
                        set_freedrive(True)
                    else:
                        print("\n[CANCELLED]")
                    key = None

                if key == " ":
                    if leader.freedrive_on:
                        stop_following()
                        set_freedrive(False)
                    else:
                        pending = "freedrive"
                        print("\nEnable freedrive on the UR3e. Should the UR5e follow? "
                              "(y = follow, moving slowly to match the pose if needed / n = freedrive only / "
                              "other = cancel). Clear the workspace.")
                elif key == "e":
                    if following:
                        stop_following()
                    elif leader.freedrive_on:
                        pending = "follow"
                        print("\nShould the UR5e follow? It will move slowly to match the UR3e pose if needed. "
                              "(y = yes / other = cancel)")
                    else:
                        print("\n[FOLLOW] Enable UR3e freedrive first (SPACE)")
                elif key == "g":
                    if pedal is None:
                        print("\n[GRIPPER] The gripper is off (started with --no-gripper)")
                    else:
                        set_gripper(0.0 if grip_cmd > 0.5 else 1.0, "keyboard")
                elif key == "r":
                    if recorder.recording:
                        print("\n[REC] Already recording (S = save, D = discard)")
                    elif not following:
                        print("\n[REC] The UR5e must be following the UR3e to record (SPACE, then y)")
                    else:
                        print()
                        recorder.start()
                elif key == "c":
                    recorder.cut()  # split the recording here and continue with the next task (--next-task)
                elif key == "s":
                    recorder.save()
                elif key == "d":
                    recorder.discard()
                elif key == "v":
                    if camera_names:
                        display = not display
                        if not display:
                            cv2.destroyAllWindows()
                            globals()["_window_ready"] = False
                elif key == "q":
                    print("\nQuitting...")
                    break

                # ── foot pedal -> gripper (works with or without following) ──
                if pedal is not None:
                    target = gripper_target(args.pedal_mode, pedal.update(), grip_cmd)
                    if target is not None and target != grip_cmd:
                        set_gripper(target, f"pedal {bit_name(args.pedal_input)}")

                # ── observe, act ────────────────────────────────────────────
                action = leader.get_action()
                if following:
                    action = follower.send_action(action)  # arm command first: never wait on cameras
                obs = follower.get_observation()

                on_step(obs, action, following, recorder)

                if display:
                    show_cameras(obs, camera_names)

                joints = [f"{obs[f'{n}.pos']:.2f}" for n in JOINT_NAMES]
                state = f"{'FREEDRIVE' if leader.freedrive_on else '         '} | {'FOLLOW' if following else '      '}"
                rec = f"REC {recorder.part_label}{recorder.frames:5d}fr" if recorder.recording else "           "
                grip = f" | GRIP {'closed' if grip_cmd > 0.5 else 'open  '}" if pedal is not None else ""
                stale = f" | STALLED: {','.join(recorder.stalled)}" if recorder.stalled else ""
                print(f"\r{rec} | {state}{grip}{stale} | UR5e q={joints}   ", end="", flush=True)

                sleep_t = dt - (time.time() - t_start)
                if sleep_t > 0:
                    time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception:
        import traceback

        print("\n\n*** teleop stopped by an error (the UR5e is being stopped): ***")
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()
        for step in (stop_following, recorder.finalize, lambda: leader.set_freedrive(False), follower.disconnect,
                     leader.disconnect):
            try:
                step()
            except Exception as e:  # keep cleaning up the rest
                print(f"cleanup error: {e}")
        print("Disconnected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
