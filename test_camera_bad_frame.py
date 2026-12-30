"""
A corrupt camera frame (an MJPG decode error or a failed read) must be skipped, not stop the stream.

LeRobot's OpenCVCamera reads in a background thread that logs a warning on a bad frame and carries on (it only gives up
after 10 failures in a row). This test feeds it a fake capture that fails in different ways and checks that new frames keep
arriving afterwards. No camera or robot needed.

    python test_camera_bad_frame.py
"""

import logging
import sys
import time

import cv2
import numpy as np

from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

logging.getLogger().setLevel(logging.ERROR)  # the expected "Error reading frame" warnings are noise here


class FakeCapture:
    """Returns numbered frames; read #fail_cv raises cv2.error, reads in fail_ret return (False, None)."""

    def __init__(self, fail_cv=(3,), fail_ret=(6, 7)):
        self.n, self.fail_cv, self.fail_ret = 0, set(fail_cv), set(fail_ret)

    def read(self):
        self.n += 1
        time.sleep(0.005)
        if self.n in self.fail_cv:
            raise cv2.error("imdecode_: empty buffer (corrupt MJPG frame)")
        if self.n in self.fail_ret:
            return False, None
        return True, np.full((480, 640, 3), self.n % 250, np.uint8)

    def isOpened(self):
        return True

    def release(self):
        pass


class FakeCam(OpenCVCamera):
    """OpenCVCamera whose "device" is the fake capture (the real one needs hardware to count as connected)."""

    @property
    def is_connected(self) -> bool:
        return self.videocapture is not None


def run(cap: FakeCapture, wait_s: float = 1.0):
    cam = FakeCam(OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30))
    cam.videocapture = cap
    cam._start_read_thread()
    time.sleep(wait_s)
    alive, n_before = cam.thread.is_alive(), cap.n
    frame = cam.async_read(timeout_ms=500)
    time.sleep(0.3)
    advanced = cap.n > n_before
    cam._stop_read_thread()
    return alive, advanced, frame


def main() -> int:
    results = {}
    alive, advanced, frame = run(FakeCapture())
    results["decode error + 2 failed reads: thread survives"] = alive
    results["frames keep arriving after the bad ones"] = advanced
    results["the frame returned is a good one (480x640x3)"] = frame.shape == (480, 640, 3)
    alive, advanced, _ = run(FakeCapture(fail_cv=range(3, 8), fail_ret=()))  # 5 bad frames in a row
    results["5 bad frames in a row: still recovers"] = alive and advanced
    for name, ok in results.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    ok = all(results.values())
    print("\nBAD-FRAME TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
