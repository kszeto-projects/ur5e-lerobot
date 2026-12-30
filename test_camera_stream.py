"""
Live view of the side camera (Intel RealSense D435, fixed mount); --camera front for the 2nd RealSense.

Usage:
    python test_camera_stream.py                  # side camera
    python test_camera_stream.py --camera wrist   # Orbbec on the UR5e wrist
    python test_camera_stream.py --camera both    # side by side
    python test_camera_stream.py --seconds 5      # auto-quit (smoke test)

Keys: q = quit, s = save the current frame

Cameras are opened by their stable /dev/v4l/by-id path, so the numbering can change between boots.
Run test_cameras.py to list the cameras and check they work.
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

from camera_paths import camera_paths



def open_camera(name: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    path = camera_paths()[name]
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open the {name} camera at {path}")
    if name == "wrist":  # compressed video: two uncompressed streams saturate the shared USB 2.0 bus
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
    return cap


def main() -> int:
    parser = argparse.ArgumentParser(description="Live camera view")
    parser.add_argument("--camera", choices=["side", "front", "wrist", "both"], default="side")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=None, help="quit automatically after N seconds")
    args = parser.parse_args()

    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("No display found (DISPLAY is not set). Run this from a desktop session, not over plain SSH.")
        return 1

    names = ["side", "wrist"] if args.camera == "both" else [args.camera]
    caps = {n: open_camera(n, args.width, args.height, args.fps) for n in names}
    for n, cap in caps.items():
        print(f"{n}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print("Press 'q' to quit, 's' to save a frame")

    window = f"{args.camera} camera - q to quit, s to save"
    times: deque[float] = deque(maxlen=30)  # rolling FPS over the last 30 frames
    start = time.time()
    saved = 0
    fails: dict[str, int] = {}

    try:
        while True:
            frames = []
            for n, cap in list(caps.items()):
                ok, frame = cap.read()
                if not ok:
                    # The first reads after opening often fail, and a camera that re-enumerates on USB needs
                    # reopening (its /dev/video node can change): retry, then reopen, before giving up.
                    fails[n] = fails.get(n, 0) + 1
                    if fails[n] % 15 == 0:
                        print(f"No frames from the {n} camera for a while; reopening it...")
                        cap.release()
                        time.sleep(1.0)
                        try:
                            caps[n] = cap = open_camera(n, args.width, args.height, args.fps)
                        except RuntimeError as e:
                            print(e)
                    if fails[n] >= 150:
                        print(f"Failed to grab a frame from the {n} camera (is it still on USB? check dmesg)")
                        return 1
                    time.sleep(0.03)
                    continue
                fails[n] = 0
                cv2.putText(frame, n, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                frames.append(frame)

            if len(frames) < len(caps):
                cv2.waitKey(1)
                continue
            times.append(time.time())
            if len(times) > 1:
                fps = (len(times) - 1) / (times[-1] - times[0])
                cv2.putText(frames[0], f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow(window, np.hstack(frames) if len(frames) > 1 else frames[0])

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                for n, f in zip(names, frames):
                    path = f"camera_{n}_live_{saved}.jpg"
                    cv2.imwrite(path, f)
                    print(f"Saved {path}")
                saved += 1
            if args.seconds is not None and time.time() - start >= args.seconds:
                break
    finally:
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
