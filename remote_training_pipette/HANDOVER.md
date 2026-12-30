# Handover: training SmolVLA for the UR5e marker-insert task

You are picking this up on the remote GPU machine. The robot PC (a Jetson AGX Orin, where the robot, cameras and the
rest of the repo live) is not reachable from here. This file carries over what the session on the robot PC learned.
Read it fully, then follow `README_REMOTE_TRAINING.md` (the step-by-step commands).

## 1. The project in two lines
A UR3e leader arm, moved by hand, drives a UR5e follower arm with a Robotiq 2F-85 gripper (foot pedal). Two cameras:
`external` (fixed RealSense) and `wrist` (Orbbec Gemini 335Lg). Demonstrations are recorded as LeRobot datasets and used to
fine-tune SmolVLA (450M) policies, which then run on the robot PC.

## 2. Your job
Train SmolVLA on `dataset/` (the bundle's dataset, `ur5e_marker_insert`) starting from the base model
`lerobot/smolvla_base`, then hand the trained model folder back to the user so they can copy it to the robot PC.
That is all. Do not change the dataset.

## 3. The dataset
- 24 episodes, 36,574 frames, 30 fps. LeRobot dataset format v3.0, videos are AV1 (decoded with pyav).
- Task string on every frame: "pick up the marker from the black container, insert it into the small hole, then place it
  back in the container".
- `observation.state` and `action`: 7 values: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3 (rad) and
  gripper (0 = open, 1 = closed).
- Images: `observation.images.external` and `observation.images.wrist`, 480x640 RGB.
- Each episode: reach the marker, close the gripper, insert it into a small hole while still holding it, withdraw,
  lower it into the container, open the gripper. Episodes are slow (about 70 s in the first ones; later ones may be faster).
- Scene: black circular container and a small hole fixture on a T-slot aluminium table, seen from an oblique, low external
  camera. This is a different scene and robot-base position from the earlier pitcher task.

## 4. Decisions already made (do not reopen without a reason)
- **Start from `lerobot/smolvla_base`, not from the earlier pitcher checkpoint.** I compared the images and joint ranges:
  the external camera view has no overlap with the pitcher data (that one was top-down on a dark table), and wrist_2 and
  wrist_3 ranges do not overlap at all. The pitcher checkpoint therefore gives little. It is deliberately not in the bundle.
  If the user later wants an A/B comparison, they must send the checkpoint (`checkpoint` and `both` modes need it).
- Camera mapping in training: `external -> camera1`, `wrist -> camera2`, `--policy.empty_cameras=1` (third slot empty).
  This is already in `train_smolvla_pipette.sh`. Keep it: the robot runner is written for this layout.
- Defaults: 10,000 steps, batch 32, save every 2,000. Suggested: if the loss is still dropping at the end, rerun with
  `STEPS=20000`. For GPUs under 16 GB use `BATCH=8` or 16.

## 5. How to run it
Follow `README_REMOTE_TRAINING.md`. In short: unpack the tarball, create a Python 3.12 venv with a CUDA torch,
`pip install -e "./lerobot[smolvla]"`, run `./train_smolvla_pipette.sh base` (inside tmux or nohup).
The script checks CUDA first, and after training it checks that the saved normaliser matches this dataset's statistics.

**Success looks like:** the line `OK: action normalisation matches the new dataset`, and a folder
`outputs/ur5e_pipette_from_base/checkpoints/last/pretrained_model` containing `model.safetensors` (~0.9 GB),
`config.json`, and the `policy_preprocessor*` / `policy_postprocessor*` files.
**If it prints WARNING:** the model must not be used on the robot (the runner would scale joints with the wrong ranges).
Report it to the user instead of fixing it silently.

## 6. What happens after you finish (so you can brief the user)
On the robot PC the model goes into `deploy/ur5e_marker_smolvla/model`, and runs through
`deploy/run_gpu.sh` (a Docker image with GPU inference; the runner is `deploy/ur5e_grasp_smolvla/run_smolvla_ur5e.py`).
Things the user should know when they test it:
- The runner names the fixed camera `external`. It also accepts older checkpoints trained with `overhead` by aliasing,
  but a model trained from this dataset uses `external` natively.
- The runner's gripper close was driven by a vision trigger tuned for the pitcher handle. It does not apply to the marker
  task. The policy has to decide the gripper itself, so expect to check how it handles the grasp and the release.
- The pitcher policy never learned to commit to a grasp on its own (the predicted gripper stayed near 0). That can recur
  here. Mention the gripper channel when you report results.
- Live tests are the user's to start. Never command the robot.

## 7. Facts that were hard to find (so you don't repeat the work)
- Inference works only in Docker on the robot PC. Training has no such limit: any NVIDIA GPU with the steps above is fine.
- The robot PC's lerobot source is upstream `huggingface/lerobot` pinned at 83a9ac3 plus UR5e/UR3e classes in
  `lerobot_patches/`. The bundle's `lerobot/` is the same 0.7.1 source. Training itself does not use the UR classes.
- Datasets recorded by this setup store the gripper inside `observation.state` (7 values). An earlier checkpoint's config
  listed a 6-value state, which I could not explain. It is not an issue for training from the base model, but if a
  checkpoint is ever used as the start, verify the state shape first.
- Video decode errors are almost always a missing AV1 decoder: `pip install -U av`, and check ffmpeg has libdav1d.

## 8. Open questions for the user (ask, do not decide)
- How many more episodes will they record? 24 is small for this task. More helps more than more steps.
- Do they want the pitcher checkpoint compared against this run? (They would need to send it.)

## 9. Limits of this handover
Nothing here was verified by a training run: the dataset and the README steps were only checked statically on the robot PC.
If a step fails, report the exact error to the user. Do not invent a fix to the dataset or normalisation.
Do not push anything to GitHub or upload the dataset or model outside this machine and the user's USB drive.
