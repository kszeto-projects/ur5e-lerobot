"""
Find and test the connected USB cameras.

Linux: lists /dev/video* nodes, keeps the ones that deliver color frames (skips depth / infrared / Bayer /
metadata nodes), groups them by camera, and prints the stable /dev/v4l/by-id path for each.
Windows/macOS: falls back to probing OpenCV indices.

For every color stream it opens the camera, measures FPS, and saves one frame.

Usage:
    python test_cameras.py [--out DIR] [--width 640] [--height 480] [--no-save]
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2

COLOR_FORMATS = {"YUYV", "UYVY", "MJPG", "NV12", "NV21", "RGB3", "BGR3", "YU12", "YV12", "RGBP"}
# Mounting role of each camera, matched against the camera name (case-insensitive).
ROLES = {"realsense": "side", "orbbec": "wrist"}  # RealSense D435 = fixed side camera (a 2nd one is "front", see camera_paths.py), Orbbec = on the UR5e wrist


def role_of(name: str) -> str | None:
    return next((role for key, role in ROLES.items() if key in name.lower()), None)


# A node that also offers any of these is a depth / infrared stream (e.g. RealSense IR offers UYVY + Y8I).
NON_COLOR_FORMATS = {"GREY", "Y8I", "Y12I", "Y16", "Z16", "BA81"}


def v4l2_formats(dev: str) -> set[str]:
    """Pixel formats a /dev/video node offers (via v4l2-ctl). Empty for metadata nodes."""
    try:
        out = subprocess.run(
            ["v4l2-ctl", "-d", dev, "--list-formats"], capture_output=True, text=True, timeout=5
        ).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return set()
    return {m.strip() for m in re.findall(r"\[\d+\]: '([^']+)'", out)}


def linux_color_cameras() -> list[dict]:
    """[{index, dev, name, formats, by_id}] for every /dev/videoN that provides color frames."""
    by_id = {}
    for link in Path("/dev/v4l/by-id").glob("*") if Path("/dev/v4l/by-id").is_dir() else []:
        by_id.setdefault(os.path.realpath(link), str(link))

    have_v4l2_ctl = subprocess.run(["which", "v4l2-ctl"], capture_output=True).returncode == 0
    cams = []
    for dev in sorted(Path("/dev").glob("video*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0)):
        index = int(dev.name.removeprefix("video"))
        name_file = Path(f"/sys/class/video4linux/{dev.name}/name")
        name = name_file.read_text().strip() if name_file.exists() else dev.name
        formats = v4l2_formats(str(dev)) if have_v4l2_ctl else set()
        if have_v4l2_ctl and (not (formats & COLOR_FORMATS) or (formats & NON_COLOR_FORMATS)):
            continue  # depth / infrared / bayer / metadata node
        cams.append(
            {"index": index, "dev": str(dev), "name": name, "formats": formats, "by_id": by_id.get(str(dev.resolve()))}
        )
    if not have_v4l2_ctl:
        print("(v4l2-ctl not found: probing every /dev/video node; depth/IR nodes may show up too.\n"
              " Install with: sudo apt install v4l-utils)\n")
    return cams


def generic_cameras(max_index: int = 10) -> list[dict]:
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cams = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            cams.append({"index": i, "dev": str(i), "name": f"camera {i}", "formats": set(), "by_id": None})
        cap.release()
    return cams


def test_camera(cam: dict, width: int, height: int, out_dir: Path | None) -> bool:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam["index"], backend)
    if not cap.isOpened():
        print("    FAILED to open")
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(10):  # warm up / flush buffer
        cap.read()

    frame, frames, t0 = None, 0, time.time()
    while time.time() - t0 < 2.0:
        ok, f = cap.read()
        if ok:
            frame, frames = f, frames + 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if frame is None:
        print("    opened, but no frames were returned")
        return False
    print(f"    OK: {w}x{h}, ~{frames / 2.0:.0f} fps, mean pixel {frame.mean():.0f}")
    if out_dir is not None:
        label = cam["role"] or re.sub(r"\W+", "_", cam["name"].split(":")[0]).strip("_").lower()
        path = out_dir / f"camera_{label}.jpg"
        cv2.imwrite(str(path), frame)
        print(f"    saved {path}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Find and test USB cameras")
    parser.add_argument("--out", default=".", help="directory for saved test frames")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--no-save", action="store_true", help="don't save test frames")
    args = parser.parse_args()

    print("Scanning for cameras...\n")
    cams = linux_color_cameras() if sys.platform.startswith("linux") else generic_cameras()
    if not cams:
        print("No cameras found.")
        return 1

    out_dir = None if args.no_save else Path(args.out)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    working = 0
    for cam in cams:
        cam["role"] = role_of(cam["name"])
        print(f"[{cam['role'] or 'unlabeled'}] index {cam['index']}: {cam['name']}  ({cam['dev']})")
        if cam["formats"]:
            print(f"    formats: {', '.join(sorted(cam['formats']))}")
        if cam["by_id"]:
            print(f"    stable path: {cam['by_id']}")
        working += test_camera(cam, args.width, args.height, out_dir)
        print()

    print(f"{working}/{len(cams)} color stream(s) working.")
    print("Use the stable path (or index) as `index_or_path` in OpenCVCameraConfig.")
    return 0 if working == len(cams) else 1


if __name__ == "__main__":
    sys.exit(main())
