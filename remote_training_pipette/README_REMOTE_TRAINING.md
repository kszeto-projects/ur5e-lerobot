# Train SmolVLA on the UR5e marker-insert dataset (remote machine)

Files you were given:
- `remote_training_pipette_bundle.tar.gz` (~1.0 GB): dataset, training script and the LeRobot 0.7.1 source
- this README

Dataset `ur5e_marker_insert`: 24 episodes, 36,574 frames at 30 fps. Task text (same on every frame):
"pick up the marker from the black container, insert it into the small hole, then place it back in the container".
State and action are 7 values each: 6 UR5e joint angles in rad plus the gripper (0 = open, 1 = closed).
Cameras: `external` (fixed) and `wrist`. Training starts from the SmolVLA base model, not from the earlier pitcher model.

## Requirements
- Linux with an NVIDIA GPU. 16 GB VRAM or more for the default batch size 32; for 8-12 GB use `BATCH=8`.
- Python 3.12 or newer, about 15 GB free disk, internet access.
- On the first run the script downloads `lerobot/smolvla_base` (~0.9 GB) and the SmolVLM2 backbone (~1 GB) from Hugging Face.

## Steps
1. Unpack the bundle (optional integrity check: `sha256sum remote_training_pipette_bundle.tar.gz`, expected value is in `SHA256.txt` next to it)
   ```
   tar xzf remote_training_pipette_bundle.tar.gz
   cd remote_training
   ```
2. Create the environment (CUDA build of PyTorch):
   ```
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install torch torchvision
   python -c "import torch; print(torch.cuda.is_available())"     # must print True
   pip install -e "./lerobot[smolvla]"
   ```
3. Train from the base model:
   ```
   ./train_smolvla_pipette.sh base
   ```
   Defaults: 10,000 steps, batch 32, checkpoint saved every 2,000 steps. Override with environment variables, e.g.
   ```
   STEPS=20000 BATCH=16 ./train_smolvla_pipette.sh base
   ```
   10,000 steps at batch 32 is about 9 passes over the data. If the loss is still falling at the end, run again with
   `STEPS=20000`. Use `tmux` or `nohup` so a dropped connection does not stop the run.
4. When it finishes the script prints `OK: action normalisation matches the new dataset`. If it prints WARNING, do not use
   that model on the robot; send me the output.
5. Copy the model back to the robot PC:
   ```
   outputs/ur5e_pipette_from_base/checkpoints/last/pretrained_model
   ```
   Put it on the robot PC at `deploy/ur5e_marker_smolvla/model` (the whole folder, including `model.safetensors`,
   the config and the preprocessor/postprocessor files). It is about 0.9 GB.

Intermediate checkpoints are in `outputs/ur5e_pipette_from_base/checkpoints/<step>/`.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `No CUDA GPU visible to PyTorch` | Reinstall a CUDA build of torch from pytorch.org matching the driver |
| CUDA out of memory | `BATCH=8` (or 16) |
| Video decoding error (AV1) | The videos are AV1. Install a recent `av` (`pip install -U av`); on Linux make sure ffmpeg/libdav1d is present |
| Hugging Face download fails | Check internet or proxy; log in with `huggingface-cli login` if the network requires it |
| Training is slow on data loading | Raise `WORKERS=8` |

## Notes
- The model is trained with `external` mapped to `camera1` and `wrist` to `camera2`, with the third camera slot left
  empty (the same layout as the pitcher models).
- The training script is generic: it also supports `checkpoint` and `both`, but this bundle has no earlier checkpoint,
  so only `base` works.
