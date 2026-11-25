# UR5e + LeRobot

Integration of a Universal Robots UR5e arm and Robotiq 2F gripper with [LeRobot](https://github.com/huggingface/lerobot) for imitation learning data collection and policy training.

## Hardware

| Component | Details |
|---|---|
| Robot arm | Universal Robots UR5e (e-Series) |
| Gripper | Robotiq 2F-85 or 2F-140 (tool I/O port) |
| Camera | Intel RealSense D435 (overhead mount) |
| Workstation | Windows 10/11, Python 3.12 |

## What's Working

- RTDE connection to UR5e (joint states, TCP pose, control)
- Robotiq gripper control via URCap text protocol (port 63352)
- D435 camera capture at 1280×720 @ 30fps via OpenCV
- `UR5eRobot` adapter implementing the LeRobot `Robot` base class
- Observation loop at 30 Hz: 7-dim state (6 joints + gripper) + overhead image
- Freedrive teleoperation with keyboard-controlled episode recording

## Repository Structure

```
├── robotiq_gripper.py       # Robotiq 2F gripper driver (URCap text protocol)
├── teleop_freedrive.py      # Freedrive teleoperation + episode recording
├── test_connection.py       # RTDE connection validation
├── test_cameras.py          # Camera discovery and index detection
├── test_camera_stream.py    # Live camera feed with FPS overlay
├── test_gripper.py          # Gripper activation and motion test
├── test_gripper_port.py     # Network port scan for gripper
├── test_robot_adapter.py    # Full adapter observation loop test
└── lerobot/
    └── src/lerobot/robots/
        └── ur5e.py          # UR5eRobot + UR5eConfig LeRobot adapter
```

## Setup

### 1. Network

Connect the UR5e control box to your workstation via Ethernet. Set a static IP on the robot:

```
Pendant → Settings → System → Network
  IP:      192.168.1.100
  Subnet:  255.255.255.0
```

Set a static IP on your workstation in the same subnet (e.g. `192.168.1.50`).

Enable Remote Control on the pendant:
```
Settings → System → Remote Control → Enable
```

Verify connectivity:
```bash
ping 192.168.1.100
```

### 2. Python Environment

Requires **Python 3.12**. Create a virtual environment:

```bash
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
# or
source .venv/bin/activate    # Linux/macOS
```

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

Install `ur_rtde` — download the correct wheel for your Python version from PyPI:

```
https://pypi.org/project/ur-rtde/#files
```

Pick `ur_rtde-1.6.5-cp312-cp312-win_amd64.whl` (adjust for your platform/version), then:

```bash
pip install ur_rtde-1.6.5-cp312-cp312-win_amd64.whl
```

Install LeRobot and remaining dependencies:

```bash
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e "." --no-deps
pip install torch torchvision numpy>=2.0.0,<2.3.0 "opencv-python>=4.9.0,<4.14.0" \
    pillow einops draccus huggingface-hub filelock fsspec requests \
    gymnasium safetensors packaging termcolor tqdm scipy pyyaml pymodbus
cd ..
```

Copy the UR5e adapter into LeRobot:

```bash
# The file lerobot/src/lerobot/robots/ur5e.py is included in this repo.
# The lerobot/ directory is a separate clone — apply ur5e.py to it manually
# or use the version already present if cloned alongside this repo.
```

Install the Robotiq gripper driver (no pip package needed — included in this repo):
```bash
# robotiq_gripper.py is used directly from the project root
```

### 4. Gripper Setup

The Robotiq gripper must be activated via the pendant before use:

```
Pendant → Installation → URCaps → Robotiq Gripper → Activate
```

The gripper communicates through the UR controller on port 63352 using the Robotiq URCap text protocol.

### 5. Validate the Setup

Run each test in order:

```bash
# 1. Robot connection
python test_connection.py

# 2. Camera
python test_cameras.py          # find camera index
python test_camera_stream.py    # live preview (press q to quit)

# 3. Gripper
python test_gripper_port.py     # confirm port 63352 is open
python test_gripper.py          # open/close test

# 4. Full adapter
python test_robot_adapter.py    # 30Hz observation loop
```

Expected output from `test_robot_adapter.py`:
```
Observation features: {'observation.state': (7,), 'observation.images.overhead': (480, 640, 3)}
...
90 frames in 3.0s = 30.0 Hz
observation.state: shape=torch.Size([7]), dtype=torch.float32
observation.images.overhead: shape=torch.Size([480, 640, 3]), dtype=torch.uint8
```

## Teleoperation

```bash
python teleop_freedrive.py
```

**Controls:**

| Key | Action |
|---|---|
| `SPACE` | Toggle freedrive on/off (physically guide the arm) |
| `R` | Start recording episode |
| `S` | Stop and save episode |
| `D` | Discard current episode |
| `Q` | Quit |

Episodes are saved as `.pt` files in the `episodes/` directory. Each file contains a list of `{obs, action}` frame dicts at 30 Hz.

**Workflow:**
1. Run the script — confirm the status line is printing
2. Press `R` to start a new episode
3. Press `SPACE` to enable freedrive — guide the arm through the task
4. Press `SPACE` to disable freedrive (arm holds position)
5. Press `S` to save or `D` to discard, then repeat

## Robot Adapter

The `UR5eRobot` class in `lerobot/src/lerobot/robots/ur5e.py` implements the LeRobot `Robot` interface:

```python
from lerobot.robots.ur5e import UR5eConfig, UR5eRobot

config = UR5eConfig(
    id="ur5e_main",
    ip="192.168.1.100",
    camera_indices={"overhead": 3},  # OpenCV camera index
    camera_width=640,
    camera_height=480,
    camera_fps=30,
    joint_speed=0.5,       # rad/s — keep low during development
    joint_acceleration=0.5,
)

with UR5eRobot(config) as robot:
    obs = robot.get_observation()
    # obs["observation.state"]          → torch.Tensor shape [7]
    # obs["observation.images.overhead"] → torch.Tensor shape [480, 640, 3]
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `RTDEControlInterface` hangs | Enable Remote Control on pendant |
| Gripper not responding | Activate via pendant URCaps, confirm port 63352 is open |
| Robot in protective stop | Clear fault on pendant before connecting |
| Camera lag | `cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)` already set |
| `freedriveMode()` fails | No program should be running on the pendant |
| pip 403 errors | Add trusted-host config (see SSL section above) |

## Dependencies

- [ur_rtde](https://gitlab.com/sdurobotics/ur_rtde) — RTDE interface for UR robots
- [LeRobot](https://github.com/huggingface/lerobot) — imitation learning framework
- [PyTorch](https://pytorch.org/) — tensor operations and policy training
- [OpenCV](https://opencv.org/) — camera capture
- [pymodbus](https://github.com/pymodbus-dev/pymodbus) — Modbus diagnostics
