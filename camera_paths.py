"""Resolve camera device paths at runtime.

Cameras: `side` (fixed RealSense D435 at the side of the workspace), `front` (second RealSense D435 facing the robot,
optional) and `wrist` (Orbbec Gemini 335Lg on the UR5e). Both RealSenses have the same USB ids and no USB serial, so they
are told apart by the USB port they are plugged into (REALSENSE_PORTS below): if you move a camera to another port,
update that table.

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
# USB port path of each RealSense (the "usb-0:<port>:" part of /dev/v4l/by-path/...). Check with `ls -l /dev/v4l/by-path`.
REALSENSE_PORTS = {"side": "3.1", "front": "4.1"}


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


def _by_path(dev: str) -> str:
    """The stable /dev/v4l/by-path link of /dev/videoN (the node itself if there is none)."""
    node = os.path.basename(dev)
    for link in glob.glob("/dev/v4l/by-path/*"):
        if os.path.basename(os.path.realpath(link)) == node:
            return link
    return dev


def _find_color(vendor: str, name: str, port: str | None = None) -> str:
    """Stable by-path link (falls back to /dev/videoN) of the colour stream of the camera with this USB vendor id
    (and, if `port` is given, plugged into that USB port)."""
    for dev in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[len("/dev/video"):])):
        link = _by_path(dev)
        if port is not None and f"usb-0:{port}:" not in link:
            continue
        if _is_color_node(dev, vendor):
            return link
    where = f" on USB port {port}" if port else ""
    raise RuntimeError(f"{name} colour stream{where} not found (is it plugged in? check `dmesg | grep usb`)")


def find_realsense_color(camera: str = "side") -> str:
    """Colour stream of the RealSense mounted as `camera` ("side" or "front"), found by its USB port."""
    return _find_color(REALSENSE_VENDOR, f"RealSense ({camera})", REALSENSE_PORTS[camera])


def find_orbbec_color() -> str:
    return _find_color(ORBBEC_VENDOR, "Orbbec")


def camera_paths(front: bool = True) -> dict[str, str]:
    """{"side": ..., "wrist": ..., "front": ...}. `front` is left out if that camera is not plugged in (or front=False)."""
    paths = {"side": find_realsense_color("side"), "wrist": find_orbbec_color()}
    if front:
        try:
            paths["front"] = find_realsense_color("front")
        except RuntimeError:
            pass
    return paths
