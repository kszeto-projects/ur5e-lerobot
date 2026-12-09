"""Resolve camera device paths at runtime.

The RealSense D435 exposes several /dev/video nodes (depth, IR, metadata, colour). Its
/dev/v4l/by-id/...-index0 link is ambiguous: the depth node and the colour node both claim it, and
udev points it at whichever enumerated last, so it can land on the depth stream (Z16), which OpenCV
cannot open. We pick the colour node (YUYV) explicitly. The Orbbec by-id link is unambiguous.
"""
import glob
import os
import subprocess

REALSENSE_VENDOR = "8086"
ORBBEC_BY_ID = "/dev/v4l/by-id/usb-Orbbec_R__Orbbec_Gemini_335Lg_CP4R84P000G2-video-index0"


def _is_realsense_color(dev: str) -> bool:
    node = os.path.basename(dev)
    try:
        usb = os.path.realpath(f"/sys/class/video4linux/{node}/device/..")
        with open(os.path.join(usb, "idVendor")) as f:
            if f.read().strip() != REALSENSE_VENDOR:
                return False
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "'YUYV'" in out or "'MJPG'" in out


def find_realsense_color() -> str:
    """Return the stable by-path link (falls back to /dev/videoN) of the RealSense colour stream."""
    for dev in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[len("/dev/video"):])):
        if _is_realsense_color(dev):
            node = os.path.basename(dev)
            for link in glob.glob("/dev/v4l/by-path/*"):
                if os.path.basename(os.path.realpath(link)) == node:
                    return link
            return dev
    raise RuntimeError("RealSense colour stream not found (is it plugged in? check `dmesg | grep usb`)")


def camera_paths() -> dict[str, str]:
    return {"overhead": find_realsense_color(), "wrist": ORBBEC_BY_ID}
