"""Resolve camera device paths at runtime.

The RealSense D435 exposes several /dev/video nodes (depth, IR, metadata, colour). Its
/dev/v4l/by-id/...-index0 link is ambiguous: the depth node and the colour node both claim it, and
udev points it at whichever enumerated last, so it can land on the depth stream (Z16), which OpenCV
cannot open. We pick the colour node (YUYV) explicitly. The Orbbec Gemini 335Lg has the same problem: which
/dev/video node (and which by-id index) is the colour stream changes between plug-ins (the by-id -index0 link was the colour
stream one time and the depth stream (Z16) the next), so the Orbbec colour node is also found by its format (MJPG/YUYV).
"""
import glob
import os
import subprocess

REALSENSE_VENDOR = "8086"
ORBBEC_VENDOR = "2bc5"


def _is_color_node(dev: str, vendor: str) -> bool:
    node = os.path.basename(dev)
    try:
        usb = os.path.realpath(f"/sys/class/video4linux/{node}/device/..")
        with open(os.path.join(usb, "idVendor")) as f:
            if f.read().strip() != vendor:
                return False
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "'YUYV'" in out or "'MJPG'" in out


def _find_color(vendor: str, name: str) -> str:
    """Stable by-path link (falls back to /dev/videoN) of the colour stream of the camera with this USB vendor id."""
    for dev in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[len("/dev/video"):])):
        if _is_color_node(dev, vendor):
            node = os.path.basename(dev)
            for link in glob.glob("/dev/v4l/by-path/*"):
                if os.path.basename(os.path.realpath(link)) == node:
                    return link
            return dev
    raise RuntimeError(f"{name} colour stream not found (is it plugged in? check `dmesg | grep usb`)")


def find_realsense_color() -> str:
    return _find_color(REALSENSE_VENDOR, "RealSense")


def find_orbbec_color() -> str:
    return _find_color(ORBBEC_VENDOR, "Orbbec")


def camera_paths() -> dict[str, str]:
    return {"external": find_realsense_color(), "wrist": find_orbbec_color()}
