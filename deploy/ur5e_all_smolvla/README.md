# ur5e_all_smolvla – robot PC deployment

Fine-tuned `lerobot/smolvla_base` on episodes [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19] of `ur5e_pitcher_snapshot_21ep`, checkpoint step 10,000 of 10,000, batch 32, final training loss 0.012.

Task instructions seen in training:
- `grasp the clear pitcher`
- `pour water from the clear pitcher into the cup`

Offline check at packaging time (predicted vs recorded actions on a training episode):

```
episode 0: 300 frames, task='grasp the clear pitcher'
  joint |pred-recorded| mean (rad): [0.0091 0.0083 0.0119 0.019  0.0173 0.0133]  max: [0.062 0.05  0.083 0.099 0.11  0.049]
  gripper open/closed agreement: 100.0%
  latency: chunk inference 228 ms (every 50 steps), queued step 3.3 ms
```

## Contents

| Path | What |
|---|---|
| `model/` | Trained checkpoint: weights, config, pre/post-processors (normalisation stats, camera renaming overhead->camera1 / wrist->camera2), tokenizer |
| `hf_cache/` | SmolVLM2 config + tokenizer files, so loading needs **no internet** |
| `run_smolvla_ur5e.py` | Inference script (live robot, dry run, offline check) |
| `run.sh` | Wrapper: sets offline HF paths, fills in the checkpoint and the default task text |
| `MODEL_INFO.json` | Training run, dataset, tasks, git commit, offline-check numbers |

## Requirements on the robot PC

The existing LeRobot environment used for recording (LeRobot 0.7.1 with the `ur5e_follower` robot,
`ur_rtde`, `robotiq_gripper.py` in the project root, `pyrealsense2` for the overhead RealSense).
Nothing new to install.

**GPU strongly recommended.** The policy predicts 50 actions (1.7 s) at a time; the arm holds still while
the next chunk is computed:

| Device | Chunk inference | Effect |
|---|---|---|
| RTX 5060 Ti | ~0.2-0.25 s | short pause every 1.7 s |
| CPU (16 threads) | ~3.9 s | arm stops ~4 s between every 1.7 s of motion – usable only for slow checks |

## Steps

```bash
tar xzf ur5e_all_smolvla.tar.gz && cd ur5e_all_smolvla
source <robot-pc-lerobot-venv>/bin/activate

# 0. (optional) check the model loads and matches recorded data – needs the dataset folder
./run.sh offline --dataset /path/to/ur5e_pitcher_snapshot_21ep --episodes 0 --max-frames 200

# 1. find camera ids; use the SAME overhead/wrist cameras as during recording (640x480 @ 30 fps)
lerobot-find-cameras realsense     # overhead: note the serial number
lerobot-find-cameras opencv        # wrist

# 2. pendant: Remote Control on, no program running. Dry run = live inference, arm never moves.
./run.sh robot --overhead realsense:<serial> --wrist opencv:<index> --gripper-open-pct <same as recording> --dry-run

# 3. first live run: short, hand on the e-stop
./run.sh robot --overhead realsense:<serial> --wrist opencv:<index> --gripper-open-pct <same as recording> --duration 10
```

**RealSense image settings:** the overhead camera is opened as colour only (RGB, no depth, like the dataset)
with the camera's automatic exposure/white balance. If the recording set fixed values, pass the same ones:
`--overhead realsense:<serial>,exposure=150,gain=64,white_balance=4600`. Check the recording command or
`teleop_main.py` on this PC for the camera config that was used.

Start pose: put the arm where the demos started, or let the script move there slowly (asks first).
Average demo start pose:

```bash
--home 4.880 -1.671 -1.962 3.629 0.175 -3.133
```

## Safety layers (robot mode)

- Refuses to start if the arm is outside the joint range seen in training (`--force` overrides).
- Every target is clipped to the training joint range +0.1 rad (`--box-margin`).
- At most 0.05 rad per joint per tick (= 1.5 rad/s, `--max-step`), enforced by `ur5e_follower.send_action`.
- Stops by itself after `--duration` seconds (default 30); asks for confirmation before moving.
- Ctrl-C → `servoStop` + disconnect. The pendant e-stop always wins.
- Gripper is commanded open/closed only (threshold 0.5), as in the teleop data.

## Useful flags

| Flag | Default | Notes |
|---|---|---|
| `--task` | – (required) | must match a training instruction exactly: "grasp the clear pitcher", "pour water from the clear pitcher into the cup" |
| `--n-action-steps` | 50 | lower (e.g. 25) = re-plans more often, more reactive, more pauses |
| `--ip` | 192.168.0.99 | UR5e controller |
| `--device` | cuda if available | `--device cpu` to force CPU |
| `--no-gripper` | off | run without the Robotiq |
| `--overhead` | – | `realsense:<serial>[,exposure=N,gain=N,white_balance=N]` |
| `--wrist` | – | `opencv:<index or /dev/videoN>` (or `realsense:<serial>`) |

## Troubleshooting

- *"start pose is outside the training data range"*: move the arm toward the demo start pose or pass `--home`.
- *Many "overran" ticks*: inference is too slow for 30 Hz on this machine (see GPU note above).
- *RealSense not found / busy*: close realsense-viewer or any other process using it; replug USB 3.
- *Arm moves toward the wrong place*: check overhead/wrist are not swapped and the camera views match the recordings.
