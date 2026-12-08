"""
Freedrive the UR3 (leader) and mirror its joint angles on the UR5 (follower), over RTDE.

Controls:
  SPACE   - toggle UR3 freedrive. When turning it ON you are asked whether the UR5 should follow:
              y = UR5 slowly moves to match the UR3's pose (if needed), then freedrive + follow start
              n = freedrive only, UR5 does not move
              any other key = cancel (freedrive stays off)
  E       - toggle FOLLOW on/off while the UR3 is in freedrive (same confirmation / slow match move)
  Q       - quit (freedrive and following are always stopped on exit)

SAFETY: the UR5 moves while FOLLOW is on. Keep both e-stops in reach and the workspace clear.
UR5 joint steps are clipped to --max-step rad per cycle.

Usage:
  python teleop_freedrive.py [--leader-ip 192.168.0.111] [--follower-ip 192.168.0.99]

Requires Remote Control enabled on both pendants and no program running.
"""

import argparse
import math
import os
import select
import sys
import time

import numpy as np
import rtde_control
import rtde_receive

TWO_PI = 2 * math.pi
JOINT_LIMIT = 6.1  # UR joints are +-2*pi; keep targets inside this
ALIGN_TOLERANCE = 0.05  # rad; below this the arms count as already aligned

# ── keyboard input (non-blocking, cross-platform) ────────────────────────────
if os.name == "nt":
    import msvcrt

    class Keyboard:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def get_key(self) -> str | None:
            if msvcrt.kbhit():
                try:
                    return msvcrt.getch().decode("utf-8").lower()
                except UnicodeDecodeError:
                    return None
            return None

else:
    import termios
    import tty

    class Keyboard:
        """Raw single-key reads from stdin (needs a real terminal)."""

        def __enter__(self):
            if not sys.stdin.isatty():
                raise RuntimeError("teleop_freedrive.py needs an interactive terminal for keyboard input")
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            return self

        def __exit__(self, *exc):
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

        def get_key(self) -> str | None:
            if select.select([sys.stdin], [], [], 0)[0]:
                return sys.stdin.read(1).lower()
            return None


def compute_offset(leader_q, follower_q) -> np.ndarray:
    """Per-joint multiple of 2*pi that maps each leader joint to the equivalent physical angle closest to
    the follower, kept inside +-JOINT_LIMIT. Needed because a joint can have accumulated several turns
    (e.g. a wrist reading -1630 rad) while the follower's joints are within +-2*pi."""
    leader = np.asarray(leader_q, dtype=float)
    k = np.round((np.asarray(follower_q) - leader) / TWO_PI)
    aligned = leader + k * TWO_PI
    while np.any(aligned > JOINT_LIMIT):
        aligned = np.where(aligned > JOINT_LIMIT, aligned - TWO_PI, aligned)
    while np.any(aligned < -JOINT_LIMIT):
        aligned = np.where(aligned < -JOINT_LIMIT, aligned + TWO_PI, aligned)
    return aligned - leader


def main():
    parser = argparse.ArgumentParser(description="UR3 freedrive leader -> UR5 follower over RTDE")
    parser.add_argument("--leader-ip", default="192.168.0.111", help="UR3 (leader) IP")
    parser.add_argument("--follower-ip", default="192.168.0.99", help="UR5 (follower) IP")
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--max-step", type=float, default=0.05, help="max UR5 joint step per cycle (rad)")
    args = parser.parse_args()

    print(f"Connecting to UR3 (leader) at {args.leader_ip} and UR5 (follower) at {args.follower_ip}...")
    leader_r = leader_c = follower_r = follower_c = None
    freedrive_on = False
    following = False
    pending = None  # None | 'freedrive' | 'follow': waiting for a y/n answer
    offset = np.zeros(6)

    try:
        leader_r = rtde_receive.RTDEReceiveInterface(args.leader_ip)
        leader_c = rtde_control.RTDEControlInterface(args.leader_ip)
        follower_r = rtde_receive.RTDEReceiveInterface(args.follower_ip)
        follower_c = rtde_control.RTDEControlInterface(args.follower_ip)
        print("Connected.\n")
        print(__doc__)
        print("─" * 50)

        dt = 1.0 / args.hz

        def leader_target() -> np.ndarray:
            return np.asarray(leader_r.getActualQ()) + offset

        def match_and_follow() -> bool:
            """Slowly move the UR5 onto the UR3 pose if needed, then start mirroring. True on success."""
            nonlocal following, offset
            follower_q = follower_r.getActualQ()
            offset = compute_offset(leader_r.getActualQ(), follower_q)
            target = leader_target()
            diff = float(np.max(np.abs(target - np.asarray(follower_q))))
            if diff > ALIGN_TOLERANCE:
                print(f"\n[FOLLOW] UR5 is {diff:.2f} rad from the UR3 pose; moving it slowly to match...")
                if not follower_c.moveJ(target.tolist(), 0.2, 0.3):
                    print("[FOLLOW] UR5 move failed (protective stop, limits or unreachable pose). Not following.")
                    return False
            following = True
            print("[FOLLOW ON]  UR5 is mirroring the UR3")
            return True

        def set_freedrive(on: bool):
            nonlocal freedrive_on
            if on:
                leader_c.freedriveMode()
                print("[FREEDRIVE ON]  Guide the UR3 freely")
            else:
                leader_c.endFreedriveMode()
                print("[FREEDRIVE OFF] UR3 holding position")
            freedrive_on = on

        with Keyboard() as kb:
            while True:
                t_start = time.time()
                key = kb.get_key()

                # ── answer to "should the UR5 follow?" ─────────────────────
                if pending and key is not None:
                    answered, pending = pending, None
                    if key == "y":
                        # UR3 is still holding position here, so the UR5 can safely match it first.
                        if match_and_follow() and answered == "freedrive":
                            set_freedrive(True)
                        elif answered == "freedrive":
                            print("[FREEDRIVE] Not enabled (UR5 could not match). Press SPACE to retry.")
                    elif key == "n" and answered == "freedrive":
                        set_freedrive(True)
                    else:
                        print("\n[CANCELLED]")
                    key = None

                if key == " ":
                    if freedrive_on:
                        if following:
                            follower_c.servoStop()
                            following = False
                            print("\n[FOLLOW OFF] UR5 stopped")
                        set_freedrive(False)
                    else:
                        pending = "freedrive"
                        print("\nEnable freedrive on the UR3. Should the UR5 follow? "
                              "(y = follow, moving slowly to match the pose if needed / n = freedrive only / "
                              "other = cancel). Clear the workspace.")

                elif key == "e":
                    if following:
                        follower_c.servoStop()
                        following = False
                        print("\n[FOLLOW OFF] UR5 stopped")
                    elif freedrive_on:
                        pending = "follow"
                        print("\nShould the UR5 follow? It will move slowly to match the UR3 pose if needed. "
                              "(y = yes / other = cancel)")
                    else:
                        print("\n[FOLLOW] Enable UR3 freedrive first (SPACE)")

                elif key == "q":
                    print("\nQuitting...")
                    break

                # ── mirror: stream the UR3 joint angles to the UR5 ──────────
                if following:
                    present = np.asarray(follower_r.getActualQ())
                    target = present + np.clip(leader_target() - present, -args.max_step, args.max_step)
                    target = np.clip(target, -JOINT_LIMIT, JOINT_LIMIT)
                    follower_c.servoJ(target.tolist(), 0.5, 0.5, dt, 0.1, 300)

                ql = [f"{j:.2f}" for j in leader_r.getActualQ()]
                qf = [f"{j:.2f}" for j in follower_r.getActualQ()]
                state = f"{'FREEDRIVE' if freedrive_on else '         '} | {'FOLLOW' if following else '      '}"
                print(f"\r{state} | UR3={ql} UR5={qf}   ", end="", flush=True)

                sleep_t = dt - (time.time() - t_start)
                if sleep_t > 0:
                    time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        for step in (
            lambda: follower_c.servoStop() if follower_c and following else None,
            lambda: leader_c.endFreedriveMode() if leader_c and freedrive_on else None,
            lambda: follower_c.stopScript() if follower_c else None,
            lambda: leader_c.stopScript() if leader_c else None,
            lambda: follower_c.disconnect() if follower_c else None,
            lambda: leader_c.disconnect() if leader_c else None,
            lambda: follower_r.disconnect() if follower_r else None,
            lambda: leader_r.disconnect() if leader_r else None,
        ):
            try:
                step()
            except Exception as e:  # keep cleaning up the rest
                print(f"cleanup error: {e}")
        print("Disconnected.")

 
if __name__ == "__main__":
    main()
