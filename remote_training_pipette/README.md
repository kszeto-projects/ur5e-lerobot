# Train SmolVLA on the UR5e pipette pick-and-place dataset

Needs: Linux, an NVIDIA GPU (>= 16 GB VRAM recommended for batch 32; use BATCH=8 on 8-12 GB), Python >= 3.12,
internet (downloads `lerobot/smolvla_base` ~0.9 GB and the SmolVLM2 backbone ~1 GB from Hugging Face on first run).

## Build the bundle (robot PC, after recording and finalizing the dataset)
```
./make_bundle.sh ../datasets/<pipette_dataset>                                        # base-model start only
./make_bundle.sh ../datasets/<pipette_dataset> ../deploy/ur5e_all_smolvla/model       # also allow START=checkpoint (+0.9 GB)
```
The tarball is gitignored: copy it with USB/scp.

## Train (laptop)
1. `tar xzf remote_training_pipette_bundle.tar.gz && cd remote_training`
2. Environment with a CUDA build of PyTorch:
   ```
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install torch torchvision                    # check torch.cuda.is_available() is True
   pip install -e "./lerobot[smolvla]"             # the exact LeRobot source used on the robot PC (0.7.1)
   ```
3. `./train_smolvla_pipette.sh base`  |  `checkpoint`  |  `both`
   (env: `STEPS=10000 BATCH=32 LR=5e-5 ./train_smolvla_pipette.sh both`)
4. Copy `outputs/<run>/checkpoints/last/pretrained_model` back to the robot PC as `deploy/ur5e_pipette_smolvla/model`.

## Choosing the starting point
The scene (base position relative to the side camera) and the task differ from the pitcher models, so it is not
obvious which start is better. `both` trains the two with identical settings; compare them on the robot with the same
number of trials. `checkpoint` keeps what the earlier model learned about the UR5e and the wrist camera; it will
likely forget the pitcher tasks. After each run the script checks that the output model normalises with the NEW
dataset's statistics (it prints OK or WARNING); if it warns, do not use that model on the robot.

State/action are 7-dim (6 joints in rad + gripper 0=open..1=closed). Cameras: side -> camera1 (datasets recorded before the rename call it external), wrist -> camera2
(third slot left empty), same as the pitcher models.
