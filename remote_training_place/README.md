# Train SmolVLA on the "place the clear pitcher down" dataset

Needs: Linux, an NVIDIA GPU (>= 16 GB VRAM recommended for batch 32; use BATCH=8 on 8-12 GB), Python >= 3.12, internet (downloads the ~0.9 GB lerobot/smolvla_base model and the ~1 GB SmolVLM2 backbone from Hugging Face on first run).

1. Unpack:  `tar xzf remote_training_place_bundle.tar.gz && cd remote_training`
2. Environment with a CUDA build of PyTorch (https://pytorch.org/get-started/locally):
   ```
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install torch torchvision                      # check torch.cuda.is_available() is True
   pip install -e "./lerobot[smolvla]"               # the exact LeRobot source used on the robot PC (0.7.1)
   ```
3. Train:  `./train_smolvla_place.sh`   (e.g. `BATCH=16 STEPS=10000 ./train_smolvla_place.sh`)
4. Copy `outputs/ur5e_place_smolvla/checkpoints/last` back to the robot PC.

Dataset `ur5e_place_pitcher`: 7 episodes, 5,201 frames @ 30 fps, one task: "place the clear pitcher down".
State/action are 7-dim (6 joints in rad + gripper 0=open..1=closed). Cameras: overhead -> camera1, wrist -> camera2
(third camera slot left empty), matching the grasp model.
