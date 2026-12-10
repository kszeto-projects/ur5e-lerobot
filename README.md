# UR3e / UR5e + LeRobot

Integration of Universal Robots arms with [LeRobot](https://github.com/huggingface/lerobot) for imitation learning data collection: a **UR3e leader** (hand-guided in freedrive) and a **UR5e follower** that mirrors its joint angles. Optional Robotiq 2F gripper and camera support on the follower.

## Hardware

| Component | Details |
|---|---|
| Leader arm | Universal Robots UR3e, `192.168.0.111` |
| Follower arm | Universal Robots UR5e, `192.168.0.99` |
| Gripper | Robotiq 2F-85 or 2F-140 (tool I/O port), optional, not yet tested on this setup |
| Camera | Optional (e.g. Intel RealSense D435 via OpenCV), not required for the freedrive test |
| Workstation | Linux aarch64 (Jetson, JetPack 6), Python 3.12 |

## What's Working

- RTDE connection to both arms (`test_connection.py ur3|ur5`)
- UR3 freedrive with the UR5 mirroring its joint angles, with a slow "match pose" move before following (`teleop_freedrive.py`)
- `UR5eFollower` (LeRobot `Robot`) and `UR3eLeader` (LeRobot `Teleoperator`) classes
- Robotiq gripper control via URCap text protocol (port 63352), code written but untested here

## Repository Structure

```
├── teleop_main.py           # main script: UR3e leader -> UR5e follower, cameras, recording
├── pedal.py                 # foot pedal (UR digital input over RTDE) with debounce
├── test_pedal.py            # test the pedal over RTDE
├── record_demo.py           # LeRobotDataset recorder used by teleop_main.py (--selftest)
├── teleop_freedrive.py      # UR3 freedrive leader -> UR5 follower (RTDE only, no cameras)
├── test_connection.py       # RTDE connection test: ur3 / ur5
├── test_robot_adapter.py    # Read-only test of the UR5eFollower LeRobot class
├── robotiq_gripper.py       # Robotiq 2F gripper driver (URCap text protocol)
├── test_cameras.py          # Camera discovery and index detection
├── test_camera_stream.py    # Live camera feed with FPS overlay
├── test_gripper.py          # Gripper activation and motion test
├── test_gripper_port.py     # Network port scan for gripper
├── test_gripper_modbus.py   # Gripper Modbus diagnostics
├── scan_modbus.py           # Modbus scan
└── lerobot/                 # separate clone of huggingface/lerobot (untracked here)
    └── src/lerobot/
        ├── robots/ur5e_follower/          # UR5eFollower + UR5eFollowerConfig  (added)
        └── teleoperators/ur3e_leader/     # UR3eLeader + UR3eLeaderConfig      (added)
```

The two added packages are registered in `robots/utils.py` (`ur5e_follower`) and `teleoperators/utils.py` (`ur3e_leader`) so `make_robot_from_config` / `make_teleoperator_from_config` resolve them. `lerobot/` is a separate clone and is not tracked in this repo, so if you re-clone it, copy those two packages and the two small `utils.py` branches over.

## Setup

### 1. Network

Connect both arms to the workstation over Ethernet on the same subnet (here `192.168.0.x`). Set the IPs on each pendant:

```
Pendant → Settings → System → Network
```

Enable Remote Control on **both** pendants (and make sure no program is running and there is no protective stop):
```
Settings → System → Remote Control → Enable
```

Verify connectivity:
```bash
ping 192.168.0.111   # UR3e
ping 192.168.0.99    # UR5e
```

### 2. Python Environment

LeRobot requires **Python ≥ 3.12**. On Ubuntu 22.04 (Python 3.10 system default) without sudo, use [uv](https://github.com/astral-sh/uv):

```bash
pip install uv                       # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
```

Windows: `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`.

#### Corporate network / SSL inspection (Zscaler etc.)

If your network does SSL inspection, add trusted hosts to pip before installing:

```
# C:\Users\<you>\AppData\Roaming\pip\pip.ini  (Windows)
# ~/.config/pip/pip.ini                        (Linux/macOS)

[global]
trusted-host = pypi.org
               files.pythonhosted.org
               pypi.python.org
```

### 3. Install Dependencies

`ur_rtde` (this is all `teleop_freedrive.py` and `test_connection.py` need):

```bash
uv pip install ur_rtde numpy
```

On aarch64 there may be no prebuilt wheel, so pip compiles it from source (a few minutes). On Windows you can install a downloaded wheel from https://pypi.org/project/ur-rtde/#files instead.

LeRobot and the remaining dependencies:

```bash
git clone https://github.com/huggingface/lerobot.git
uv pip install -e lerobot --no-deps
uv pip install "numpy>=2.0.0,<2.3.0" "opencv-python>=4.9.0,<4.14.0" \
    pillow einops draccus huggingface-hub filelock fsspec requests \
    gymnasium safetensors packaging termcolor tqdm scipy pyyaml pymodbus
```

PyTorch:

```bash
# CPU build (works everywhere)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

> **Jetson note:** NVIDIA's Jetson CUDA wheels for torch are Python 3.10 only, and the default PyPI aarch64 wheels use CUDA 13, which JetPack 6 (CUDA 12.6) cannot run. With Python 3.12 on a Jetson you get CPU torch, which is enough for data collection and the robot classes. For GPU training use a 3.12 build compiled for Jetson or train on another machine.

### 4. Gripper Setup (optional)

The Robotiq gripper must be activated via the pendant before use:

```
Pendant → Installation → URCaps → Robotiq Gripper → Activate
```

The gripper communicates through the UR controller on port 63352 using the Robotiq URCap text protocol. `robotiq_gripper.py` is used directly from the project root; no pip package is needed.

### 5. Validate the Setup

```bash
# 1. Robot connections (receive + control interfaces)
python -u test_connection.py ur5
python -u test_connection.py ur3
python -u test_connection.py ur5 --ip 192.168.0.50   # override IP
python -u test_connection.py ur3 --no-control        # receive-only

# 2. LeRobot follower class (read-only, does not move the arm)
python -u test_robot_adapter.py --no-gripper

# 3. Camera (optional)
python test_cameras.py          # find camera index
python test_camera_stream.py    # live preview (press q to quit)

# 4. Gripper (optional)
python test_gripper_port.py     # confirm port 63352 is open
python test_gripper.py          # open/close test
```

Use `python -u` so output is not buffered if a step hangs.

## Freedrive Teleoperation (UR3 → UR5)

```bash
python teleop_freedrive.py
python teleop_freedrive.py --leader-ip 192.168.0.111 --follower-ip 192.168.0.99 --max-step 0.05
```

Needs an interactive terminal. **The UR5 moves while following: keep both e-stops in reach and the workspace clear.**

| Key | Action |
|---|---|
| `SPACE` | Toggle UR3 freedrive. When turning it on you are asked whether the UR5 should follow |
| `E` | Toggle follow while the UR3 is in freedrive |
| `Q` | Quit (freedrive and following are always stopped on exit) |

When enabling freedrive, answer the prompt:

- `y`: if the poses differ by more than 0.05 rad, the UR5 slowly moves (`moveJ`, 0.2 rad/s) onto the UR3's pose, then freedrive and following start
- `n`: freedrive only, the UR5 does not move
- any other key: cancel

Notes:

- UR5 joint steps are clipped to `--max-step` rad per cycle (teleop_main default 0.08, about 2.4 rad/s at 30 Hz) and targets are kept within ±6.1 rad. In `teleop_main.py`, `--lookahead` (default 0.05 s) and `--gain` (default 600) set how tightly the UR5e tracks the UR3e: lower lookahead and higher gain track tighter but jerkier.
- Each leader joint is mapped to the equivalent physical angle (multiple of 2π) closest to the follower's, so a joint that has accumulated many turns (the UR3 wrist_3 has read about −1630 rad) does not command the UR5 to spin hundreds of turns.
- If the UR5's match move fails (protective stop, limits, unreachable pose), it prints a message and does not start following.

## Recording Demonstrations (LeRobotDataset)

`teleop_main.py` is the main script: UR3e leader, UR5e follower, live view of both cameras (`overhead` = RealSense, `wrist` = Orbbec), and recording through `record_demo.py` into a [LeRobotDataset](https://github.com/huggingface/lerobot).

```bash
python teleop_main.py                       # task "grasp the clear pitcher", dataset datasets/ur5e_grasp_pitcher
python teleop_main.py --task "pick up the beans"
python teleop_main.py --dataset-name beans_v1 --dataset-root datasets   # an existing dataset is appended to, not overwritten
```

Keys: `SPACE` freedrive (then `y` to follow), `R` start recording, `S` stop and save, `D` discard, `V` camera window, `E` toggle follow, `Q` quit.

- Recording only works while the UR5e is following the UR3e, so every recorded `action` was really sent to the arm.
- Per frame (30 Hz): `observation.state` (6 UR5e joint angles, rad), `observation.images.overhead`, `observation.images.wrist` (480×640 RGB, stored as MP4), `action` (the 6 joint targets sent to the UR5e) and the `task` text.
- Saving an episode encodes the video and takes roughly as long as the episode itself (5 s of video took 5 s), so the UR5e pauses briefly while it saves.
- Quit with an unsaved episode and it is discarded: press `S` first.
- Check the recorder without any robot: `python record_demo.py --selftest`.
- Camera note: both cameras share one USB 2.0 bus, so the wrist camera streams MJPG (uncompressed it stalls after a few seconds).

Extra packages for recording: `uv pip install datasets pandas pyarrow av jsonlines` (do not install `lerobot[dataset]`: it pulls in `opencv-python-headless`, which breaks the camera window).

## Foot Pedal -> Gripper

A foot pedal wired to **Configurable Input 4 (CI4)** on the UR3e controls the Robotiq gripper on the UR5e. The pedal is read over RTDE from the UR3e (CI4 is bit 12 of the digital input field), debounced in software (80 ms), and drives the gripper through the UR5e.

```bash
python test_pedal.py                     # check the pedal over RTDE (press it a few times)
python test_pedal.py --discover          # find which input the pedal is on
python teleop_main.py                    # teleop; the pedal controls the gripper (default)
python teleop_main.py --pedal-mode hold
python teleop_main.py --no-gripper       # run without the gripper and pedal
```

- `--pedal-mode toggle` (default): each press closes the gripper, the next press opens it. `hold`: closed while the pedal is pressed.
- `--gripper-open-pct 40` (default): an "open" command opens the gripper to only 40% of its full opening; closing always goes all the way. Use `100` for fully open. The recorded gripper value stays 0 (open) .. 1 (closed) regardless of this limit.
- Other options: `--pedal-input CI4`, `--pedal-debounce-ms 80`. `G` toggles the gripper from the keyboard for testing.
- Keep the pedal released when the script starts: that level is taken as "released".
- The gripper works whether or not the UR5e is following, and `gripper.pos` (0 open, 1 closed) is part of the recorded `observation.state` and `action`.
- The gripper is reached through the Robotiq URCap socket (port 63352) on the UR5e. If that port does not answer, `teleop_main.py` stops with an error (use `--no-gripper` to run without it). Check Installation -> URCaps -> Robotiq on the pendant.

## LeRobot Classes

```python
from lerobot.robots.ur5e_follower import UR5eFollower, UR5eFollowerConfig
from lerobot.teleoperators.ur3e_leader import UR3eLeader, UR3eLeaderConfig

follower = UR5eFollower(UR5eFollowerConfig(id="ur5e_follower", ip="192.168.0.99", use_gripper=False))
leader = UR3eLeader(UR3eLeaderConfig(id="ur3e_leader", ip="192.168.0.111"))

follower.connect()
leader.connect()

obs = follower.get_observation()   # {"shoulder_pan.pos": rad, ..., "wrist_3.pos": rad, ["gripper.pos": 0-1], <cameras>}

leader.set_freedrive(True)         # hand-guide the UR3
leader.align_to(follower.get_joint_positions())
follower.send_action(leader.get_action())   # servoJ, clipped by max_relative_target
```

- Joint names: `shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3`; units are radians. The gripper is `gripper.pos`, 0 (open) to 1 (closed).
- `UR5eFollowerConfig` options: `ip`, `use_gripper`, `max_relative_target`, `joint_limit`, `control_hz`, servo parameters, and `cameras` (any LeRobot `CameraConfig`, e.g. `OpenCVCameraConfig`).
- `UR3eLeaderConfig` options: `ip`, `use_gripper`. Without a leader gripper, set the command with `leader.set_gripper(value)`.
- `UR5eFollower.move_to(joints)` does a blocking slow `moveJ`, used to align the follower before streaming.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `RTDEControlInterface` hangs | Enable Remote Control on the pendant (each arm separately), no program running |
| Gripper not responding | Activate via pendant URCaps, confirm port 63352 is open |
| Robot in protective stop | Clear fault on pendant before connecting |
| `freedriveMode()` fails | No program should be running on the pendant |
| UR5 does not follow / "move failed" | Check protective stop; the UR5 may be too far from the UR3 pose or the path hits a limit, move it closer by hand first |
| No output when a script hangs | Run with `python -u` (unbuffered) |
| `torch.cuda.is_available()` is False | Expected on Jetson with Python 3.12, see the Jetson note above |
| pip 403 errors | Add trusted-host config (see SSL section above) |

## Dependencies

- [ur_rtde](https://gitlab.com/sdurobotics/ur_rtde) — RTDE interface for UR robots
- [LeRobot](https://github.com/huggingface/lerobot) — imitation learning framework
- [PyTorch](https://pytorch.org/) — tensor operations and policy training
- [OpenCV](https://opencv.org/) — camera capture
- [pymodbus](https://github.com/pymodbus-dev/pymodbus) — Modbus diagnostics
