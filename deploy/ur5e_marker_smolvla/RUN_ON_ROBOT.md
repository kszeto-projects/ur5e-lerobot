# Running the marker model on the robot

Model: `deploy/ur5e_marker_smolvla/model` (SmolVLA, 20k steps on `ur5e_marker_insert`, 24 episodes).
Run everything from the repo root: `cd ~/Documents/Hunger_Games/ur5e-lerobot`

Before you start: pendant in Remote Control, no program running, marker in the black container, scene set up as
in the recordings, hand on the e-stop.

## 1. Dry run (arm never moves)

```bash
MODEL=marker deploy/run_gpu.sh robot --dry-run --duration 20 \
  --task "pick up the marker from the black container, insert it into the small hole, then place it back in the container" \
  --no-vision-close --grip-release-sec 0.5
```

Check: the camera window shows the `side` (the model's `external`) and `wrist` views (not swapped), and the logged targets stay close to
the current pose.

## 2. First live run (short)

Same command without `--dry-run`, 10 s. It asks for confirmation before moving.

```bash
MODEL=marker deploy/run_gpu.sh robot --duration 10 \
  --task "pick up the marker from the black container, insert it into the small hole, then place it back in the container" \
  --no-vision-close --grip-release-sec 0.5
```

Optionally start from the demos' average start pose (moved to slowly after confirmation):
`--home 5.287 -0.736 -2.077 4.386 1.570 0.583`

## 3. Full attempt

Demos take 45-80 s, so use `--duration 90` once the short runs look safe.

## Why these flags

| Flag | Why |
|---|---|
| `--task "..."` | Required. `run_gpu.sh` fills in a task only for the grasp model. The text must match training exactly. |
| `--no-vision-close` | The vision close trigger is tuned for the pitcher handle and could fire wrongly on this scene. The policy decides the grasp itself; offline it closes within 0.25 s of the demos. |
| `--grip-release-sec 0.5` | Default 0 means the gripper **never re-opens** once closed, so the marker could not be released. 0.5 s re-opens once the prediction stays open for 0.5 s; this also ignores the brief open blips seen offline right after the grasp. |

The regrasp check stays on: holding the marker, the gripper measured about 0.44 in the demos, well below the
0.80 "closed on nothing" threshold, so a real miss (about 0.8 or more) re-opens and retries, and a good grasp does not.

`run_gpu.sh` already passes `--gripper-open-pct 40` and the camera paths. If the marker demos were recorded with a
different `--gripper-open-pct` in `teleop_main.py`, pass that value too.

## What to watch

- **Grasp:** does it close on the marker, and does the measured gripper value hold steady? It should read about 0.44 with the marker
  (the demo value); about 0.8 or more means it missed, and the runner re-opens to retry.
- **Insertion:** the hole is small; watch for pushing against the fixture. The arm is limited to the training joint
  range +0.1 rad and 1.5 rad/s per joint.
- **Release:** does it open over the container at the end?
- **Pauses:** each 50-step chunk takes about 0.9 s on the Orin, so the arm pauses briefly every 1.7 s.
- Press `c` to close the gripper by hand. Ctrl-C stops the run (servoStop). The e-stop always wins.

Runs are logged in `deploy/runs/`. Bring back the log, the measured gripper values and any notes when training the
pipette model.
