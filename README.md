# UR3e / UR5e + LeRobot

Integration of Universal Robots arms with [LeRobot](https://github.com/huggingface/lerobot): a **UR3e leader** (hand-guided in freedrive) and a **UR5e follower** that mirrors its joint angles, with a Robotiq 2F-85 gripper (foot pedal) and up to three cameras (`side`, `front`, and `wrist` on the follower). The setup is used to **record demonstrations**, **fine-tune [SmolVLA](https://huggingface.co/lerobot/smolvla_base)**, and **run the trained policy live** on the UR5e (task: grasp a clear measuring pitcher, then pour it into a cup).

## Hardware

| Component | Details |
|---|---|
| Leader arm | Universal Robots UR3e, `192.168.0.111` |
| Follower arm | Universal Robots UR5e, `192.168.0.99` |
| Gripper | Robotiq 2F-85 on the UR5e (URCap socket, port 63352), controlled by a foot pedal while recording |
| Pedal | Foot pedal on the UR3e Configurable Input 4 (CI4), read over RTDE |
| Cameras | `side` Intel RealSense D435 (fixed mount), `front` a second RealSense D435 (optional, faces the robot), `wrist` Orbbec Gemini 335Lg (all streamed through OpenCV/V4L2; the wrist one as MJPG) |
| Workstation | NVIDIA Jetson AGX Orin (JetPack 6, aarch64), Python 3.12; policy inference runs in a Docker container (see below) |

## What's Working

- RTDE connection to both arms (`test_connection.py ur3|ur5`), UR3 freedrive with the UR5 mirroring it (`teleop_freedrive.py`, `teleop_main.py`).
- `UR5eFollower` (LeRobot `Robot`) and `UR3eLeader` (LeRobot `Teleoperator`) classes, Robotiq gripper control, foot-pedal gripper, two cameras.
- Demonstration recording to LeRobot datasets (`teleop_main.py`): 21 grasp+pour episodes, 7 "place pitcher down" episodes and the marker-insert episodes (24 so far, more being added).
- SmolVLA fine-tuning (done on a separate GPU machine from the remote training bundles) and **live policy runs on the UR5e** from the Jetson GPU via Docker.
- Live run: the arm opens the gripper, homes, approaches the pitcher, closes on the handle, hands off from the grasp model to the pour task and pours, with a live camera window. **It works in some runs and not others; see [Results and known limitations](#results-and-known-limitations).**

## Quick Start (day-to-day commands)

Run everything from the repo root with the project environment (`source .venv/bin/activate`).

**Before you touch the robot:** both pendants in *Remote Control* with no program running, both e-stops in reach, the workspace clear, the foot pedal released, and the cameras plugged in. Check the cameras with `python test_camera_names.py` (finds `side`, `wrist`, `front`) or `python test_cameras.py` (saves one frame per camera).

### Record marker demonstrations

Two commands, one per container the marker starts in. Each run records one task text, and new episodes are appended to the same dataset (`datasets/ur5e_marker_insert_v2`, which already holds the 24 older episodes, trimmed). Quit (`Q`) and restart with the other command to switch container. The text must match the container the marker is in, and the marker goes back into that same container.

```bash
# marker starts in the SQUARE BIN
python teleop_main.py --gripper-open-pct 60 --dataset-name ur5e_marker_insert_v2 \
  --task "pick up the marker from the square bin, insert it into the small hole, then place it back in the square bin"

# marker starts in the ROUND CONTAINER
python teleop_main.py --gripper-open-pct 60 --dataset-name ur5e_marker_insert_v2 \
  --task "pick up the marker from the round container, insert it into the small hole, then place it back in the round container"
```

Keys: `SPACE` then `y` (UR3e freedrive and the UR5e follows), `R` start recording, `C` cut here and continue with the next task (see below), `S` save, `D` discard, `G` gripper, `V` camera window, `Q` quit. Press the pedal to close the gripper on the marker and again to open it.

**Multi-step recording with `C`.** To record a sequence as separate episodes (one task text each, for a controller that hands one step at a time to the model), give the steps in order and press `C` where one ends and the next begins:

```bash
python teleop_main.py --gripper-open-pct 60 --dataset-name my_dataset \
  --task "pick up the pipette" --next-task "dispense" --next-task "place the pipette"
```

Example for the marker as three steps (a controller later passes the matching text for each step; keep it in its own dataset, separate from whole-task episodes):

```bash
python teleop_main.py --gripper-open-pct 60 --dataset-name ur5e_marker_steps_v1 \
  --task "pick up the marker from the round container" \
  --next-task "insert the marker into the small hole" \
  --next-task "place the marker back in the round container"
```

Press `C` once the marker is gripped and lifted clear, and again once it is inserted and withdrawn; do not open or close the gripper at a cut. A test recording gave 3 episodes (678 / 519 / 602 frames) with the right text each and the gripper holding 0.63 across both cuts. Quit with `Q` so the dataset is finalised.

`C` cuts the recording at that point with no pause; the following frames get the next text. A `C` after the last text, or right after a cut (empty part), is ignored. `S` saves every part as its own episode; `D` discards all parts. The status line shows the part, e.g. `REC 2/3`. The idle-start trim applies only to the first part.

Per episode: reach the marker, close the gripper, insert it into the small hole **while still holding it**, withdraw, lower it back into its container, open the gripper, then `S`. Tips:
- **Use `--gripper-open-pct 60`**, which matches how the runner opens the gripper (see [Recording](#recording-demonstrations-lerobotdataset)).
- The still start is trimmed automatically, so press `R` and start moving. Aim for smooth, steady episodes of 30-45 s.
- Vary what changes between episodes: split the episodes about half and half between the two containers, move the containers and the hole fixture a few cm, change the marker's lean and depth, and start from slightly different arm poses. Keep the cameras, the gripper opening and the task wording fixed. Include 2-3 episodes with a missed grasp followed by a regrasp, and keep 3-4 setups for the live test.
- A camera that freezes shows `STALLED: <camera>` in the status line: discard that episode (`D`).
- Count what is recorded: `python -c "import json;i=json.load(open('datasets/ur5e_marker_insert_v2/meta/info.json'));print(i['total_episodes'],'episodes',i['total_frames'],'frames')"`

### Train (on a separate GPU machine)

```bash
remote_training_pipette/make_bundle.sh datasets/ur5e_marker_insert_v2 deploy/ur5e_marker_smolvla/model   # tarball, gitignored
# copy remote_training_pipette_bundle.tar.gz and remote_training_pipette/README_REMOTE_TRAINING.md to the GPU machine
# there:  ./train_smolvla_pipette.sh base | checkpoint | both
```

`train_smolvla_pipette.sh` currently maps `side -> camera1` and `wrist -> camera2` and leaves the third slot empty; training with `front -> camera3` is not wired in yet. Copy the result (`outputs/<run>/checkpoints/last/pretrained_model`) into `deploy/<name>/model/`. To trim the idle start off an existing dataset: `python remote_training_pipette/convert_trim_dataset.py SRC DST`.

### Run a model on the robot

```bash
# dry run: live inference, the arm never moves
MODEL=marker deploy/run_gpu.sh robot --dry-run --duration 20 --no-vision-close --grip-release-sec 0.5 \
  --task "pick up the marker from the black container, insert it into the small hole, then place it back in the container"
# live run (asks for confirmation; hand on the e-stop)
MODEL=marker deploy/run_gpu.sh robot --duration 90 --home 5.287 -0.736 -2.077 4.386 1.570 0.583 --no-vision-close --grip-release-sec 0.5 \
  --task "pick up the marker from the black container, insert it into the small hole, then place it back in the container"
```

`--task` must match the text the model was trained with (the first marker model: the "black container" wording above; a model trained on the two container texts: the matching container text). `--home` moves to the demos' average start pose first. The pitcher commands are under [Running a policy on the robot](#running-a-policy-on-the-robot). Press `c` to close the gripper by hand, Ctrl-C stops the arm, and the e-stop always wins. Each run writes `deploy/runs/run_<time>.csv` (and wrist snapshots).

### Tests (no robot needed unless noted)

| Command | Checks |
|---|---|
| `python test_camera_names.py` | camera names everywhere, `camera_paths()`, old-checkpoint aliases, the recorder self-test |
| `python record_demo.py --selftest` | recording, appending, idle trimming and the stalled-camera guard on synthetic data |
| `python test_camera_bad_frame.py` | a corrupt camera frame is skipped, not fatal |
| `python test_cameras.py`, `python test_camera_stream.py --camera both` | real cameras: formats, fps, live view |
| `python test_connection.py ur3` / `ur5`, `python test_pedal.py` | arm and pedal connections (robot on) |

### Good to know

- **Camera USB ports:** the two RealSense cameras look identical, so `camera_paths.py` finds them by USB port (`side` = port 3.1, `front` = port 4.1). If you move a camera to another port, update `REALSENSE_PORTS` there (`ls -l /dev/v4l/by-path` shows the ports). Both RealSenses currently link at USB 2 speed (480 Mb/s) and still stream three cameras at 30 fps without drops; `lsusb -t` shows the link speeds.
- **Only one program can open a camera:** close other viewers before `teleop_main.py` or a policy run.
- **The wrist camera drops a corrupt frame every few seconds.** That is ignored (the camera thread skips it); only a camera that stops changing is flagged.
- **Data is not in git:** `datasets/`, model weights, the tarballs and `deploy/runs/` are gitignored. Copy bundles by USB/scp; `lerobot/` is recreated with `lerobot_patches/apply.sh`.
- **Gripper:** `--gripper-open-pct` means opposite things in `teleop_main.py` and the runner (see [Recording](#recording-demonstrations-lerobotdataset)); record marker demos with 60 so they match `run_gpu.sh`.
- Troubleshooting is at the end of this file.

## Repository Structure

```
├── teleop_main.py           # main script: UR3e leader -> UR5e follower, cameras, recording
├── pedal.py                 # foot pedal (UR digital input over RTDE) with debounce
├── record_demo.py           # LeRobotDataset recorder used by teleop_main.py (--selftest)
├── camera_paths.py          # resolves stable /dev/v4l/by-id|by-path camera paths (used by the launcher)
├── teleop_freedrive.py      # UR3 freedrive leader -> UR5 follower (RTDE only, no cameras)
├── robotiq_gripper.py       # Robotiq 2F gripper driver (URCap text protocol)
├── test_*.py, scan_modbus.py  # connection / pedal / camera / gripper / adapter tests
├── datasets/                # recorded LeRobot datasets
│   ├── ur5e_grasp_pitcher/  #   21 episodes: grasp (and pour) the clear pitcher
│   ├── ur5e_place_pitcher/  #   7 episodes (5,201 frames): "place the clear pitcher down"
│   ├── ur5e_marker_insert/  #   24 marker pick / insert / put-back episodes (cameras: external, wrist)
│   └── ur5e_marker_insert_v2/ # the same, idle starts trimmed, cameras side/wrist/front; new episodes are appended here
├── datasets_train/          # frozen training snapshot (ur5e_pitcher_snapshot_21ep), gitignored
├── remote_training/         # bundle for training on another machine (grasp+pour, Git LFS tarball)
├── remote_training_place/   # bundle for the place-pitcher dataset (gitignored tarball, README, train script)
├── remote_training_pipette/ # marker/pipette training: make_bundle.sh, train_smolvla_pipette.sh, convert_trim_dataset.py, READMEs, handover
├── deploy/                  # running trained policies on the robot (see "Running a policy")
│   ├── run_gpu.sh                 # launcher: Docker (CUDA torch) + the project .venv
│   ├── Dockerfile.gpu             # dustynv/pytorch image + camera/audio libs
│   ├── sitecustomize_gpu.py       # shims for torch 2.7 vs LeRobot 0.7.1 (container only)
│   ├── ur5e_grasp_smolvla/        # grasp-only checkpoint + THE runner script (run_smolvla_ur5e.py)
│   ├── ur5e_all_smolvla/          # grasp+pour checkpoint (weights are gitignored)
│   ├── ur5e_marker_smolvla/       # marker checkpoint trained on ur5e_marker_insert (docs: RUN_ON_ROBOT.md)
│   └── runs/                      # per-run CSV traces + wrist snapshots (gitignored)
├── lerobot_patches/         # OUR LeRobot integration (tracked): the source of truth
│   ├── apply.sh                   # clones upstream lerobot (pinned commit) into ./lerobot and applies everything below
│   ├── src/lerobot/robots/ur5e_follower/        # UR5eFollower + UR5eFollowerConfig
│   ├── src/lerobot/teleoperators/ur3e_leader/   # UR3eLeader + UR3eLeaderConfig
│   └── patches/                   # 2 small patches registering them in robots/utils.py and teleoperators/utils.py
└── lerobot/                 # upstream huggingface/lerobot clone, created by lerobot_patches/apply.sh (gitignored)
```

The two added packages are registered in `robots/utils.py` (`ur5e_follower`) and `teleoperators/utils.py` (`ur3e_leader`) so `make_robot_from_config` / `make_teleoperator_from_config` resolve them. **They live in `lerobot_patches/`, which is tracked in this repo; `lerobot/` itself is not tracked** (it is an upstream clone, gitignored). `lerobot_patches/apply.sh` clones upstream at the pinned commit (`83a9ac3`, LeRobot 0.7.1), copies the two packages in and applies the two patches; it is safe to re-run. **Edit the code in `lerobot_patches/src/`, not in `lerobot/`**, then re-run `apply.sh` (it overwrites the copies in `lerobot/`).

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
lerobot_patches/apply.sh          # clones upstream lerobot into ./lerobot and adds the UR5e/UR3e classes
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

`teleop_main.py` is the main script: UR3e leader, UR5e follower, live view of the cameras (`side` and `front` = RealSense, `wrist` = Orbbec; a camera that stops updating shows `STALLED` in the status line), and recording through `record_demo.py` into a [LeRobotDataset](https://github.com/huggingface/lerobot).

```bash
python teleop_main.py                       # task "grasp the clear pitcher", dataset datasets/ur5e_grasp_pitcher
python teleop_main.py --task "pick up the beans"
python teleop_main.py --dataset-name beans_v1 --dataset-root datasets   # an existing dataset is appended to, not overwritten
```

Keys: `SPACE` freedrive (then `y` to follow), `R` start recording, `C` cut to the next `--next-task`, `S` stop and save, `D` discard (all parts), `V` camera window, `E` toggle follow, `Q` quit.

- Recording only works while the UR5e is following the UR3e, so every recorded `action` was really sent to the arm.
- Per frame (30 Hz): `observation.state` (6 UR5e joint angles, rad), `observation.images.side`, `observation.images.wrist` and `observation.images.front` when connected (480×640 RGB, stored as MP4), `action` (the 6 joint targets sent to the UR5e) and the `task` text.
- Saving an episode encodes the video and takes roughly as long as the episode itself (5 s of video took 5 s), so the UR5e pauses briefly while it saves.
- Quit with an unsaved episode and it is discarded: press `S` first.
- Check the recorder without any robot: `python record_demo.py --selftest`.
- **The still start of each episode is trimmed automatically.** Recording keeps frames from 0.3 s before the leader first moves (`--idle-thresh 0.02` rad, `--preroll-sec 0.3`, `--no-trim-idle` to turn it off), so you can press `R` and then start moving. The first 24 marker demos had 2.8-5.4 s of a still arm at the start; a policy trained on that sat still at the start pose when run on the robot. `remote_training_pipette/convert_trim_dataset.py SRC DST` applies the same rule to an existing dataset (and gives it the `side`/`wrist`/`front` layout).
- **Gripper opening: record with `--gripper-open-pct 60` to match the runner.** The two programs read the percentage differently: `teleop_main.py` opens the gripper to `1 - pct/100` of its travel toward closed (`--gripper-open-pct 40` = a narrow opening), while `run_gpu.sh` passes `--gripper-open-pct 40` to the runner, which uses `pct/100` (a wider opening). Demos recorded with the teleop default therefore show a narrower open gripper than the runner produces, and the measured gripper value of a held object differs too (a held marker read 0.44 in those demos but 0.58-0.63 on the robot). Use `60` when recording for a model that will run with `run_gpu.sh`.
- A camera that repeats the exact same frame for 0.5 s is flagged (`STALLED: <camera>` in the status line, and a warning when you save). The wrist camera streams MJPG (uncompressed streams from several cameras on one USB 2.0 bus saturate it), and it drops a corrupt frame every few seconds, which is ignored (`python test_camera_bad_frame.py`).

Extra packages for recording: `uv pip install datasets pandas pyarrow av jsonlines` (do not install `lerobot[dataset]`: it pulls in `opencv-python-headless`, which breaks the camera window).

### Camera names

The cameras are called **`side`** (the fixed RealSense; it was `external`, and `overhead` before that), **`front`** (a second RealSense) and **`wrist`**. New recordings, `camera_paths.py`, `teleop_main.py`, `record_demo.py`, the launcher (`--side`) and the pipette training script use these names. The two RealSenses have identical USB ids and no serial number, so `camera_paths.py` tells them apart by USB port (`REALSENSE_PORTS`: `side` = port 3.1, `front` = port 4.1); if you move one to another port, update that table (`ls -l /dev/v4l/by-path`). **Existing datasets and checkpoints keep their old names** (`overhead` for the pitcher models, `external` for the first marker model: baked into their saved features and preprocessor), so: the runner automatically maps the live `side` camera to whichever name the loaded checkpoint was trained with (`--external` and `--overhead` still work as aliases of `--side`), and `record_demo.py` refuses to append `side` episodes to an old dataset with a different camera name (use a new `--dataset-name`). `python test_camera_names.py` checks all of this; `python test_camera_bad_frame.py` checks that a corrupt frame is skipped (the Orbbec's MJPG stream drops a frame every few seconds, which LeRobot's camera thread ignores).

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

## Training (SmolVLA)

Fine-tuning runs on a separate GPU machine (the Jetson only runs inference). Each bundle is self-contained: dataset, LeRobot source, training script and instructions.

| Bundle | Contents | Notes |
|---|---|---|
| `remote_training/remote_training_bundle.tar.gz` (514 MB) | `ur5e_pitcher_snapshot_21ep` (grasp + pour demos), LeRobot source, `train_smolvla.sh` | tracked with **Git LFS** (GitHub rejects files over 100 MB) |
| `remote_training_place/remote_training_place_bundle.tar.gz` (103 MB) | `ur5e_place_pitcher` (7 episodes), LeRobot source, `train_smolvla_place.sh` | gitignored; copy by USB/scp |

```bash
tar xzf remote_training_bundle.tar.gz && cd remote_training
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision && pip install -e "./lerobot[smolvla]"
./train_smolvla.sh grasp      # or: pour   (env: STEPS=10000 BATCH=32 WORKERS=4)
# place bundle: ./train_smolvla_place.sh
```

The scripts call `lerobot-train --policy.path=lerobot/smolvla_base` with the camera rename `overhead->camera1, wrist->camera2` (the pitcher datasets/models; `train_smolvla_pipette.sh` uses `side->camera1`) and `--policy.empty_cameras=1`. Copy `outputs/<run>/checkpoints/last/pretrained_model` back into `deploy/<name>/model/`.

Checkpoints in this repo (the `model.safetensors` weights are **gitignored**, ~900 MB each; the configs and processor files are tracked):

| Folder | Trained on | Tasks |
|---|---|---|
| `deploy/ur5e_grasp_smolvla/` | grasp episodes 0-10, 20k steps, batch 32 | `grasp the clear pitcher` |
| `deploy/ur5e_all_smolvla/` | 19 of the 21 episodes, 10k steps, batch 32, final loss 0.012 | `grasp the clear pitcher`, `pour water from the clear pitcher into the cup` |

There is **no trained "place pitcher down" model yet**: the place dataset only has the bundle prepared (7 episodes, fewer than the 10 planned).

## Running a policy on the robot

### GPU inference in Docker

On this Jetson the CUDA torch only works in a container (Python 3.12, torch 2.7, CUDA). `deploy/run_gpu.sh` runs the container with `--runtime nvidia --network host --privileged`, mounts the repo and `/dev`, reuses the pure-Python packages of the project `.venv`, and (when a display is available) forwards the X11 display so the camera window can open. One-time image build (adds libxcb, libgl, ffmpeg, v4l-utils, libsndfile on top of `dustynv/pytorch:2.7-r36.4.0-cu128-24.04`):

```bash
docker build -t ur5e-smolvla:gpu -f deploy/Dockerfile.gpu deploy/
```

`deploy/sitecustomize_gpu.py` (container only) makes `torch.compile` fall back to eager and defines `FlexKernelOptions`, which LeRobot 0.7.1 imports but torch 2.7 lacks. The default Docker bridge network does not work here (missing iptables raw table), hence `--network host`.

### Commands

```bash
deploy/run_gpu.sh robot --dry-run --duration 10        # live inference, the arm never moves
deploy/run_gpu.sh robot --duration 60 --home 4.880 -1.671 -1.962 3.629 0.175 -3.133   # grasp-only model
# grasp, then hand off to the pour task of the combined model:
MODEL=all THEN=all deploy/run_gpu.sh robot --task "grasp the clear pitcher" --duration 150 \
    --home 4.880 -1.671 -1.962 3.629 0.175 -3.133
deploy/run_gpu.sh offline                              # compare predictions with recorded actions (no robot)
```

`MODEL=grasp|all` picks the checkpoint (`all` needs `--task`), `THEN=all` hands off to that model's pour task after a confirmed grasp. **The UR5e moves: keep a hand on the e-stop and the workspace clear.** The script asks for confirmation (twice with `--home`: the slow `moveJ` and the start). Press `c` in an interactive terminal to close the gripper by hand; Ctrl-C stops the arm.

Every run writes `deploy/runs/run_<time>.csv` (state, predicted gripper, actions, plus the close-trigger values per tick) and `deploy/runs/run_<time>_frames/` (wrist snapshots every 0.5 s), for tuning.

### Marker model (`deploy/ur5e_marker_smolvla/`)

SmolVLA fine-tuned from `lerobot/smolvla_base` (20k steps, 24 episodes of `ur5e_marker_insert`, trained remotely with `remote_training_pipette/`). Task: pick the marker from the black container, insert it into the small hole while holding it, put it back in the container. It was trained with the camera name `external`, which is now `side` (the runner maps it), and no pitcher data. See [deploy/ur5e_marker_smolvla/RUN_ON_ROBOT.md](deploy/ur5e_marker_smolvla/RUN_ON_ROBOT.md) for the dry run and first live run:

```bash
MODEL=marker deploy/run_gpu.sh robot --dry-run --duration 20 --no-vision-close --grip-release-sec 0.5 \
    --task "pick up the marker from the black container, insert it into the small hole, then place it back in the container"
```

`--task` is required (it must match the training text), `--no-vision-close` switches off the pitcher-handle trigger, and `--grip-release-sec 0.5` lets the gripper re-open at the end (the default never re-opens once closed). Weights (`model.safetensors`) and the tarball are not in git.

### What the runner does (`deploy/ur5e_grasp_smolvla/run_smolvla_ur5e.py`)

1. **Gripper opens first.** If the gripper is closed at the start it is opened (to `--gripper-open-pct`, default 40%) before the home move.
2. **Smooth motion.** 3 flow-matching steps instead of 10 and bf16 (880 ms -> ~340 ms per chunk, difference ~0.003 rad). Chunks are planned in a background thread, time-aligned and cross-faded over `--blend 10` steps, so the arm no longer stops or jerks between chunks. Actions are clipped to a joint box (training range + `--box-margin`) and to `--max-step` per tick.
3. **Close trigger (vision).** The policy hovers at the grasp pose without committing to close (few, diverse demos). The wrist camera finds the bean-filled pitcher body by colour; when its right edge is at x 255-335 (of 640) and it fills at least 11% of the image, the arm has settled (<0.06 rad over 1 s) and has travelled at least 0.58 rad from its start pose, for 0.5 s, the gripper closes. Settings: `--gap-x-min/--gap-x-max/--gap-min-area/--gap-min-travel/--gap-hold/--gap-settle`, off with `--no-vision-close`. The policy's own close (predicted gripper > `--grip-threshold` 0.4 for 3 ticks) and the `c` key also close.
4. **Latched close.** Once closed it never re-opens (no recovery behaviour exists, so nothing is dropped or spilled).
5. **Missed-grasp recovery (grasp phase only).** 1 s after closing, a measured gripper of 0.80 or more means it closed on nothing (closed on the handle it reads ~0.73): it re-opens, waits 3 s, and tries again, up to `--max-regrasp 5` times. Not active after the hand-off.
6. **Hand-off to pour (`THEN=...`).** After the grasp has been held for 3 s the runner switches to the second checkpoint and task, without opening the gripper, and recomputes the joint safety box from that model's training range.
7. **Pour assist.** The pour policy only rolls wrist_3 ~0.5 rad then hovers, whereas the demos roll 1.4-1.9 rad, hold 4-8 s and come back. When wrist_3 has stalled, the runner rolls it on to `--pour-w3-target` (-4.6 rad) at `--pour-rate` 0.25 rad/s, holds `--pour-hold` 5 s, returns it to its grasp angle and then holds still with the gripper closed. Off with `--no-pour-assist`.
8. **Camera window.** An OpenCV window shows both cameras with the phase, gripper state and pour state (opened before the robot is touched; `--no-show` to disable).

## Results and known limitations

- **Grasp-only model, vision close:** grasps worked in several live runs (first close or after retries); the gripper holds at ~0.73 after a good grasp.
- **Grasp -> pour hand-off:** in two live runs the grasp held, the hand-off fired, and the pour assist ran all the way through (roll on, hold, return, hold still). Whether water actually reached the cup has not been checked.
- **The grasp is not reliable.** The same parameters gave a first-close grasp in some runs and missed (closed on nothing) several times in others; one run never reached the pour. The image check cannot see depth, so it sometimes fires before the fingers reach the handle. Travel >= 0.58 rad is the weakest threshold (good and bad closes were both at 0.58-0.60). The recovery covers many misses.
- **The policy itself does not commit to a grasp** (the predicted gripper stays near 0 while hovering); closing comes from the vision trigger or the `c` key. More decisive demonstrations and retraining are the proper fix ("needs more training demonstrations").
- The pour phase starts where the grasp model leaves the arm, which is outside the demos' distribution; the pour assist exists because the policy stalls there.
- The pour finishes by holding the pitcher upright and still closed; nothing puts it down.
- Things still open: a trained place-pitcher model, an arm-divergence guard, testing the remote bundles on the training laptop, pushing the git commits (this machine has no GitHub credentials).

### Possible improvement: a better leader arm

The UR3e leader is hard to demonstrate with: it has to be hand-guided in freedrive, which introduces jerk, and recording needs **two hands plus a foot pedal** (for the gripper). That makes the demonstrations harder to do smoothly. A good next step is to replace it with a **GELLO-style leader arm built for the UR5e**: a lightweight arm with the same joint layout as the follower, which maps joint-for-joint, can be moved with one hand and carries its own gripper trigger, so the foot pedal and the freedrive mode would no longer be needed. It would need a new leader class (similar to `UR3eLeader` in `lerobot_patches/`) that reads the leader's joint encoders, and the recorder and policy code would stay the same.

## Git notes

- Files over 100 MB are rejected by GitHub: `remote_training/remote_training_bundle.tar.gz` is stored with **Git LFS** (`.gitattributes`); `git lfs install` before cloning/pushing.
- Gitignored on purpose: `deploy/runs/`, `deploy/.gpu_site/` (generated shim), model weights (`deploy/ur5e_*_smolvla/model/model.safetensors`), `datasets_train/`, `remote_training_place/*.tar.gz`.
- `lerobot/` is an upstream clone and is gitignored (it was previously a dangling submodule link). Our UR5e/UR3e code is tracked in `lerobot_patches/`; run `lerobot_patches/apply.sh` after cloning this repo.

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
| `docker run` fails on the network (iptables raw) | Use `--network host` (`run_gpu.sh` already does) |
| `ImportError ... libxcb / libsndfile` in the container | Rebuild the image from `deploy/Dockerfile.gpu` |
| Camera window does not open | Check `$DISPLAY`; `run_gpu.sh` runs `xhost +SI:localuser:root`; use `--no-show` to run without it |
| Gripper closes on nothing / keeps retrying | Pitcher not between the fingers yet; see "Results and known limitations", tune the `--gap-*` flags with the saved CSV and snapshots |
| `git push` rejected (file > 100 MB) | Track the file with Git LFS, or keep it out of git |

## Dependencies

- [ur_rtde](https://gitlab.com/sdurobotics/ur_rtde) — RTDE interface for UR robots
- [LeRobot](https://github.com/huggingface/lerobot) — imitation learning framework
- [PyTorch](https://pytorch.org/) — tensor operations and policy training
- [OpenCV](https://opencv.org/) — camera capture
- [pymodbus](https://github.com/pymodbus-dev/pymodbus) — Modbus diagnostics
